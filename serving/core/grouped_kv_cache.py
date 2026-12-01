"""Shared FlashMLA pages and local Model Runner V1 prefix caching."""
from dataclasses import dataclass
from math import gcd, lcm

from .kv_cache_manager import TieredKVCacheManager, request_block_hashes


@dataclass(frozen=True)
class PrefixMatch:
    # One page range per cache group, starting at that group's first live page.
    pages: tuple
    shared_boundary: int = 0


class GroupedKVCacheManager(TieredKVCacheManager):
    """Track each group's page range over a single physical page pool, with optional lower tiers."""

    def __init__(self, layout, npu_pool, lower_pools=()):
        super().__init__(layout.block_size, npu_pool, lower_pools=lower_pools)
        self.layout = layout
        self.request_pages = {}
        self.shared_boundaries = {}
        spans = [group.block_size for group in layout.groups]
        self.hash_block_size = gcd(*spans)
        self.hit_alignment = lcm(*spans)
        for pool in self.lower_pools:
            if pool.block_size % self.hit_alignment != 0:
                raise ValueError(
                    f"[GroupedKVCacheManager] {pool.tier}: block_size {pool.block_size} "
                    f"must be a multiple of grouped alignment {self.hit_alignment}"
                )

    def _aligned(self, tokens):
        return tokens // self.hit_alignment * self.hit_alignment

    def _key(self, hashes, group_id, position):
        span = self.layout.groups[group_id].block_size
        return group_id, hashes[(position + 1) * span // self.hash_block_size - 1]

    def _lower_coarse_hash(self, hashes, pool, coarse_idx):
        fine_idx = (coarse_idx + 1) * pool.block_size // self.hash_block_size - 1
        if fine_idx >= len(hashes):
            return None
        return hashes[fine_idx]

    def _lookup_lower_grouped(self, req, hashes, num_computed_tokens):
        for pool in self.lower_pools:
            coarse = pool.block_size
            max_tokens = req.num_tokens_reached - 1
            num_coarse_blocks = max_tokens // coarse
            full_block_tokens = coarse * num_coarse_blocks
            if full_block_tokens - num_computed_tokens < coarse:
                continue
            start_idx = num_computed_tokens // coarse
            hits = 0
            for idx in range(start_idx, num_coarse_blocks):
                block_hash = self._lower_coarse_hash(hashes, pool, idx)
                if block_hash is None or pool.get_cached_block(block_hash) is None:
                    break
                hits += 1
            if hits == 0:
                continue
            gained = coarse * (start_idx + hits) - num_computed_tokens
            if gained < coarse:
                continue
            req.storage_hit_pool = pool
            req.storage_hit_blocks = hits
            return gained
        req.storage_hit_pool = None
        req.storage_hit_blocks = 0
        return 0

    def get_computed_blocks(self, req):
        if not self.enable_caching:
            return [], 0, 0

        hashes = request_block_hashes(req, self.hash_block_size)
        limit = self._aligned(min(req.num_tokens_reached - 1, len(hashes) * self.hash_block_size))
        global_group, *swa_groups = self.layout.groups
        global_pages = []
        for position in range(limit // global_group.block_size):
            page = self.npu_pool.get_cached_block(self._key(hashes, 0, position))
            if page is None:
                break
            global_pages.append(page)

        # The global hit must be contiguous. Each SWA group only needs the
        # window tail, but all groups must agree on the same end boundary.
        global_hit = self._aligned(len(global_pages) * global_group.block_size)
        for end in range(global_hit, 0, -self.hit_alignment):
            tails = tuple(
                [self.npu_pool.get_cached_block(self._key(hashes, group_id, position))
                 for position in range(group.first_page(end), group.end_page(end))]
                for group_id, group in enumerate(swa_groups, start=1)
            )
            if all(None not in tail for tail in tails):
                pages = (global_pages[:end // global_group.block_size], *tails)
                lower_hit = self._lookup_lower_grouped(req, hashes, end)
                return PrefixMatch(pages, global_hit if end < global_hit else 0), end, lower_hit
        lower_hit = self._lookup_lower_grouped(req, hashes, 0)
        return PrefixMatch((), global_hit), 0, lower_hit

    def can_fit_full_sequence(self, req, new_computed_blocks=None,
                              num_new_computed_tokens=0, num_lower_tier_tokens=0):
        # Called by the waiting phase. Bound the peak over chunked prefill,
        # rather than assuming the entire prompt fills the sliding-window cache.
        required = self.layout.peak_request_pages(req.num_tokens_reached)
        if num_new_computed_tokens and new_computed_blocks is not None:
            # Only count shared pages that cannot slide out before the end of
            # this prefill. Evictable pages still cost one free slot to pin.
            for group, pages in zip(self.layout.groups, new_computed_blocks.pages):
                last_first = group.first_page(req.num_tokens_reached - 1)
                skip = max(last_first - group.first_page(num_new_computed_tokens), 0)
                required -= sum(page.ref_cnt > 0 for page in pages[skip:])
        return required <= self.npu_pool.get_num_free_blocks()

    def allocate_slots(self, req, num_new_tokens, new_computed_blocks=None,
                       num_new_computed_tokens=0, num_lower_tier_tokens=0):
        # The simulator does not schedule a new PP1 step with a batch in flight.
        # At this point the computed prefix is safe to use for SWA reclamation.
        computed = req.num_computed_tokens + num_new_computed_tokens + num_lower_tier_tokens
        end_token = computed + num_new_tokens
        current = self.request_pages.get(req.id)
        groups = self.layout.groups
        state_pages, group_pages = current if current is not None else (
            [], [(0, []) for _ in groups])
        state_needed = self.layout.state_pages_per_request if current is None else 0
        if num_new_computed_tokens and new_computed_blocks is not None:
            group_pages = [(group.first_page(num_new_computed_tokens), pages)
                           for group, pages in zip(groups, new_computed_blocks.pages)]
        plan = []
        released = []
        adopted = []
        total_needed = state_needed
        for group, (first, pages) in zip(groups, group_pages):
            keep_from = group.first_page(computed)
            if keep_from >= first + len(pages):
                # All prior pages for this group slid out of the window.
                if current is not None:
                    released.extend(pages)
                remaining = []
            else:
                skip = max(keep_from - first, 0)
                if current is not None:
                    released.extend(pages[:skip])
                remaining = pages[skip:]
            if current is None and num_new_computed_tokens:
                adopted.extend(remaining)
            needed = max(group.end_page(end_token) - keep_from - len(remaining), 0)
            total_needed += needed
            plan.append((keep_from, remaining, needed))

        reclaimable = sum(page.ref_cnt == 1 for page in released)
        to_pin = sum(page.ref_cnt == 0 for page in adopted)
        if total_needed + to_pin > self.npu_pool.get_num_free_blocks() + reclaimable:
            return None

        self.npu_pool.touch(adopted)
        self.npu_pool.free_blocks(released)
        allocated = self.npu_pool.get_new_blocks(total_needed)
        if state_needed:
            state_pages = allocated[:state_needed]
        cursor = state_needed
        group_pages = []
        for first, remaining, needed in plan:
            group_pages.append((first, remaining + allocated[cursor:cursor + needed]))
            cursor += needed
        self.request_pages[req.id] = state_pages, group_pages
        if new_computed_blocks:
            self.shared_boundaries[req.id] = new_computed_blocks.shared_boundary
            self.num_cached_block[req.id] = num_new_computed_tokens
        if num_lower_tier_tokens > 0 and getattr(req, 'storage_hit_pool', None) is not None:
            self._recall_bytes += req.storage_hit_blocks * req.storage_hit_pool.bytes_per_block
        return allocated

    def cache_blocks(self, req, num_computed_tokens, completed=True):
        if not self.enable_caching:
            return
        hashes = request_block_hashes(req, self.hash_block_size)
        end = self._aligned(min(num_computed_tokens, len(hashes) * self.hash_block_size))
        start = self.num_cached_block.get(req.id, 0)
        if end > start:
            # Default vLLM sparse retention: publish the full-history group and
            # the SWA tails needed at a resend or an observed common-prefix junction.
            boundaries = {self._aligned(req.original_input - 1), self.shared_boundaries.get(req.id, 0)}
            _, group_pages = self.request_pages[req.id]
            for group_id, (group, (first, pages)) in enumerate(zip(self.layout.groups, group_pages)):
                span = group.block_size
                lo = max(start // span, first)
                hi = min(end // span, first + len(pages))
                positions = range(lo, hi)
                if group.sliding_window:
                    positions = sorted({position for boundary in boundaries
                                        for position in range(max(lo, group.first_page(boundary)),
                                                              min(hi, boundary // span))})
                keys = [self._key(hashes, group_id, position) for position in positions]
                blocks = [pages[position - first] for position in positions]
                self.npu_pool.cache_full_blocks(keys, blocks, 0, len(blocks))
            self.num_cached_block[req.id] = end

        if self.lower_pools and end > 0:
            stored_tokens = self.num_stored_block.get(req.id, 0)
            for pool in self.lower_pools:
                coarse = pool.block_size
                first_idx = stored_tokens // coarse
                last_idx = end // coarse
                for idx in range(first_idx, last_idx):
                    block_hash = self._lower_coarse_hash(hashes, pool, idx)
                    if block_hash is None:
                        break
                    if pool.cache_copy(block_hash):
                        self._write_through_bytes += pool.bytes_per_block
            self.num_stored_block[req.id] = end

    def free(self, req):
        self.shared_boundaries.pop(req.id, None)
        self.num_cached_block.pop(req.id, None)
        self.num_stored_block.pop(req.id, None)
        current = self.request_pages.pop(req.id, None)
        if current is not None:
            state_pages, group_pages = current
            for _, pages in group_pages:
                self.npu_pool.free_blocks(reversed(pages))
            self.npu_pool.free_blocks(state_pages)
