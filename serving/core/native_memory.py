"""Admission and page geometry for V4.1 shared KV cache arenas."""
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import warnings


H100_FLASHMLA_ESTIMATE = 'theoretical_vllm_v031_h100_flashmla'


def _ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


@dataclass(frozen=True)
class CachePageGroup:
    block_size: int
    sliding_window: int = 0

    def end_page(self, tokens):
        return _ceil_div(tokens, self.block_size)

    def first_page(self, computed_tokens):
        if not self.sliding_window:
            return 0
        # The next query is inside the window, leaving window - 1 old tokens.
        return max(0, computed_tokens - self.sliding_window + 1) // self.block_size

    def peak_pages(self, tokens, max_new_tokens):
        pages = self.end_page(tokens)
        if not self.sliding_window:
            return pages
        # At most a window tail plus a whole scheduled chunk, with up to one
        # extra page when the retained tail does not start on a page boundary.
        max_span = self.sliding_window - 1 + max_new_tokens
        return min(pages, self.end_page(max_span + self.block_size - 1))


def config_sha256(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':'),
        allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class NativePagePool:
    resident_gpu_bytes: int
    native_pages: int
    page_stride_bytes: int
    block_size: int
    pages_per_logical_block: int | None
    fixed_pages: int
    max_model_len: int
    max_num_seqs: int
    kv_cache_dtype: str
    groups: tuple[CachePageGroup, ...] = ()
    state_pages_per_request: int = 0
    max_num_batched_tokens: int = 0

    @property
    def usable_pages(self):
        return self.native_pages - self.fixed_pages

    @property
    def logical_block_bytes(self):
        if self.pages_per_logical_block is None:
            raise ValueError('Grouped caches do not have a fixed logical block size in bytes')
        return self.page_stride_bytes * self.pages_per_logical_block

    @property
    def logical_blocks(self):
        if self.pages_per_logical_block is None:
            raise ValueError('Grouped caches are sized in physical pages')
        return self.usable_pages // self.pages_per_logical_block

    @property
    def arena_bytes(self):
        return self.native_pages * self.page_stride_bytes

    def kv_bytes(self, tokens):
        if type(tokens) is not int or tokens < 0:
            raise ValueError('Native KV token count must be a nonnegative integer')
        if self.groups:
            # Cold-context footprint, excluding compressor state. Runtime SWA
            # occupancy depends on the processed prefix and scheduled chunk.
            return sum(group.end_page(tokens) for group in self.groups) * self.page_stride_bytes
        return (tokens*self.logical_block_bytes + self.block_size - 1)//self.block_size

    def peak_request_pages(self, tokens):
        if not tokens:
            return 0
        return self.state_pages_per_request + sum(
            group.peak_pages(tokens, self.max_num_batched_tokens) for group in self.groups)


def _h100_flashmla_pool(record, source_config, scope):
    """Source-derived vLLM 0.31.0 geometry for the local SM90 TP1 target.

    Mirror attention.py / compressor.py layer specs and the block-outermost
    mixed-page packing case in kv_cache_utils._get_packed_kv_cache_groups.
    The arena budget and resident bytes are synthetic profile inputs.
    """
    if any(scope.get(key) != value for key, value in dict(
            tp_size=1, pp_size=1, dp_size=16, ep_size=16, runner='v1', kv_cache_dtype='auto').items()):
        raise ValueError('The FlashMLA estimate requires local TP1/PP1/DP16/EP16 '
                         'and Model Runner V1')
    config = source_config.get('text_config', source_config)
    block, context, sequences, batch_size = (scope.get(key) for key in (
        'block_size', 'max_model_len', 'max_num_seqs', 'max_num_batched_tokens'))
    resident = record.get('resident_gpu_bytes')
    budget = record.get('kv_arena_budget_bytes')
    if any(type(n) is not int or n < 1 for n in (
            block, context, sequences, batch_size, resident, budget)):
        raise ValueError('Invalid theoretical FlashMLA cache budget or scope')
    if not scope.get('enable_chunked_prefill'):
        raise ValueError('The FlashMLA estimate requires chunked prefill')

    layers, window = config['num_hidden_layers'], config['sliding_window']
    sources = config['kv_source_layer_ids']
    ratios = [config['compress_ratios'][layer] for layer in sources]
    index_sources = set(config['index_source_layer_ids'])
    if ((config['head_dim'], config['qk_rope_head_dim'], config['index_head_dim'])
            != (512, 64, 128) or not set(sources) <= index_sources
            or sorted(ratios) != [1, 2, 2, 2] or layers < 1 or window < 1):
        raise ValueError('Unsupported model geometry for the H100 FlashMLA estimate')

    global_block, swa_block = 64, 32  # Uncompressed input tokens per page.
    mla_width = 448 + 64 * 2 + 7 + 1  # FP8 NoPE, BF16 RoPE, scales, pad.
    index_width = 128 + 4  # FP8 K plus one FP32 scale.
    alignment = 576

    global_sizes = Counter(
        _ceil_div(global_block // ratio * width, alignment) * alignment
        for ratio in ratios for width in (mla_width, index_width))
    # The global bucket mixes page sizes with unequal multiplicities (3:1),
    # so vLLM emits it whole. SWA and compressor buckets have one size each.
    if len(set(global_sizes.values())) < 2:
        raise ValueError('The FlashMLA estimate requires unequal global page-size counts')
    global_bytes = sum(size * count for size, count in global_sizes.items())
    swa_bytes = _ceil_div(swa_block * mla_width, alignment) * alignment
    ring_bytes = 8 * 2 * config['head_dim'] * 4  # [KV, score] FP32, no drafts.
    anchor = max(global_bytes, swa_bytes, ring_bytes)
    swa_groups = _ceil_div(layers, anchor // swa_bytes)
    state_groups = _ceil_div(ratios.count(2), anchor // ring_bytes)
    groups = (CachePageGroup(global_block),) + (CachePageGroup(swa_block, window),) * swa_groups
    pool = NativePagePool(
        resident_gpu_bytes=resident, native_pages=budget // anchor, page_stride_bytes=anchor,
        block_size=block, pages_per_logical_block=None, fixed_pages=1,
        max_model_len=context, max_num_seqs=sequences, kv_cache_dtype=scope['kv_cache_dtype'],
        groups=groups, state_pages_per_request=state_groups, max_num_batched_tokens=batch_size,
    )
    peak = pool.peak_request_pages(context - 1)
    if pool.usable_pages < pool.peak_request_pages(1):
        raise ValueError('Theoretical FlashMLA KV arena cannot fit even one token')
    if pool.usable_pages < sequences * peak:
        warnings.warn(
            f'Theoretical FlashMLA arena has {pool.usable_pages} usable pages; '
            f'up to {sequences * peak} would cover all sequences at their '
            'maximum context and chunk sizes. Continuing with runtime KV allocation.',
            RuntimeWarning, stacklevel=3,
        )
    return pool


def native_page_pool(record, source_config, runtime):
    """Resolve the profile's shared arena before scheduling.

    Legacy inventories retain full-history accounting. The H100 FlashMLA
    estimate uses a page pool shared by the individual cache groups.
    """
    if (not isinstance(record, dict) or record.get('schema') != 'native-v41-shared-page-pool'
            or record.get('source') not in ('native_worker_tensor_inventory', H100_FLASHMLA_ESTIMATE)
            or record.get('model_config_sha256') != config_sha256(source_config)):
        raise ValueError('V4.1 serving requires a source-matched cache inventory or estimate')
    scope = record.get('scope')
    estimate = record['source'] == H100_FLASHMLA_ESTIMATE
    # Prefix caching changes reuse, not the physical geometry of this arena.
    if not isinstance(scope, dict) or any(scope.get(key) != value for key, value in runtime.items()
                                         if not (estimate and key == 'enable_prefix_caching')):
        raise ValueError('Native cache record does not match the simulator deployment')
    if estimate:
        return _h100_flashmla_pool(record, source_config, scope)
    block, context, sequences = (scope.get(key) for key in
                                 ('block_size', 'max_model_len', 'max_num_seqs'))
    pages, stride, resident, arena = (record.get(key) for key in
        ('native_pages', 'page_stride_bytes', 'resident_gpu_bytes', 'arena_bytes'))
    if (any(type(value) is not int or value < 1 for value in
            (block, context, sequences, pages, stride, resident, arena))
            or pages*stride != arena
            or not isinstance(scope.get('kv_cache_dtype'), str)):
        raise ValueError('Native page-pool byte geometry is incomplete or inconsistent')
    groups = record.get('groups')
    if not isinstance(groups, list) or not groups:
        raise ValueError('Native cache groups are missing')
    variable, fixed = 0, 0
    for group in groups:
        if not isinstance(group, dict):
            raise ValueError('Invalid native cache group')
        size, cap, kind = (group.get(key) for key in
                          ('block_size', 'max_blocks_per_request', 'kind'))
        if any(type(value) is not int or value < 1 for value in (size, cap)):
            raise ValueError('Native cache group requires positive block geometry')
        if kind == 'CircularBufferSpec':
            fixed += cap
        elif kind in ('SlidingWindowMLASpec', 'MLAAttentionSpec'):
            if block % size or cap != (context+size-1)//size:
                raise ValueError('Native full-history group is incompatible with the logical block')
            variable += block//size
        else:
            raise ValueError(f'Unsupported native cache group: {kind}')
    if not variable or not fixed:
        raise ValueError('Native V4.1 requires variable cache and fixed compressor state')
    # The shared block pool reserves block zero. Keep one fixed state span for
    # each possible running request before allocating the full-history pool.
    pool = NativePagePool(resident, pages, stride, block, variable,
                          1+fixed*sequences, context, sequences, scope['kv_cache_dtype'])
    if pool.logical_blocks < 1:
        raise ValueError('Native KV arena has no usable blocks after reserving compressor state '
                         'and the null page')
    worst_case_blocks = sequences * ((context + block - 1) // block)
    if pool.logical_blocks < worst_case_blocks:
        warnings.warn(
            f'Native KV pool has {pool.logical_blocks} usable logical blocks; '
            f'{worst_case_blocks} would cover {sequences} sequences at the '
            f'{context}-token context limit. Continuing with runtime KV allocation '
            'and full-history sliding-window accounting.',
            RuntimeWarning, stacklevel=2,
        )
    return pool


def validate_native_request(pool, prompt, output, location):
    if any(type(n) is not int or n < 1 for n in (prompt, output)):
        raise ValueError(f'{location}: input_toks and output_toks must be positive integers')
    total_tokens = prompt + output
    if total_tokens > pool.max_model_len:
        raise ValueError(
            f'{location}: request exceeds the native KV context bound '
            f'({total_tokens} > {pool.max_model_len} tokens)')
    # The last sampled token finishes the request without needing a KV slot.
    peak_kv_tokens = total_tokens - 1
    if pool.groups:
        required = pool.peak_request_pages(peak_kv_tokens)
        available, unit = pool.usable_pages, 'group pages'
    else:
        required = _ceil_div(peak_kv_tokens, pool.block_size)
        available, unit = pool.logical_blocks, 'logical blocks'
    if required > available:
        raise ValueError(
            f'{location}: request cannot fit even with the native KV pool to itself '
            f'({peak_kv_tokens} KV tokens need {required} {unit}; {available} available)')


def validate_native_workload(path, pool, prefix_caching, request_limit=0):
    """Validate each request against the native cache arena before scheduling."""
    if not path:
        raise ValueError('Native page-pool admission requires a bounded dataset')
    prefixes = set()
    count = 0
    with open(path) as stream:
        for row_index, line in enumerate(stream, start=1):
            # Like the router, limit JSONL rows, not individual session turns.
            if request_limit > 0 and row_index > request_limit:
                break
            row = json.loads(line)
            is_session = 'sub_requests' in row
            requests = row['sub_requests'] if is_session else [row]
            if not isinstance(requests, list):
                raise ValueError(f'Workload line {row_index}: sub_requests must be a list')
            if is_session and prefix_caching and not pool.groups:
                raise NotImplementedError('Native agentic prefix caching requires a grouped page pool')
            for turn_index, request in enumerate(requests, start=1):
                location = f'Workload line {row_index}'
                if is_session:
                    location += f', turn {turn_index}'
                if not isinstance(request, dict):
                    raise ValueError(f'{location}: request must be an object')
                prompt, output = request.get('input_toks'), request.get('output_toks')
                validate_native_request(pool, prompt, output, location)
                if prefix_caching and pool.groups:
                    ids = request.get('input_tok_ids')
                    output_ids = request.get('output_tok_ids', [])
                    if (not isinstance(ids, list) or len(ids) != prompt
                            or any(type(token) is not int for token in ids)):
                        raise ValueError(f'{location}: native prefix caching requires the full prompt token IDs')
                    if (not isinstance(output_ids, list) or len(output_ids) > output
                            or any(type(token) is not int for token in output_ids)):
                        raise ValueError(f'{location}: invalid output token IDs for native prefix caching')
                elif prefix_caching and prompt + output >= pool.block_size:
                    ids = request.get('input_tok_ids')
                    if not isinstance(ids, list) or len(ids) != prompt:
                        raise ValueError('Native prefix admission requires the full prompt token IDs')
                    key = tuple(ids[:pool.block_size])
                    if len(key) == pool.block_size and key in prefixes:
                        raise NotImplementedError('Reusable prefixes need native bounded SWA replay')
                    prefixes.add(key)
                count += 1
    if not count:
        raise ValueError('Native page-pool admission requires at least one request')
    return count
