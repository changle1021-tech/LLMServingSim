"""Regression tests for the synthetic H100 V4.1 shared KV page pool."""
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from profiler.core.bundle_metadata import read_tp
from serving.core.block_pool import BlockPool, Device
from serving.core.grouped_kv_cache import GroupedKVCacheManager
from serving.core.native_memory import native_page_pool, validate_native_workload
from serving.core.request import Request


@pytest.fixture
def flashmla_profile():
    root = Path(__file__).resolve().parents[2]
    model = 'deepseek-ai/DeepSeek-V4.1-Flash-1017'
    source = json.loads((root / 'configs/model' / f'{model}.json').read_text())
    record = read_tp(root / 'profiler/perf/H100' / model / 'fp8/tp1', 'native_memory')
    return record, source


@pytest.fixture
def layout(flashmla_profile):
    record, source = flashmla_profile
    return native_page_pool(record, source, record['scope'])


def make_manager(layout, pages, caching=False):
    pool = BlockPool(Device.NPU, pages, None, layout.page_stride_bytes,
                     enable_caching=caching, cache_duplicate_blocks=caching)
    return GroupedKVCacheManager(layout, pool)


def test_flashmla_geometry(layout):
    assert layout.block_size == 16  # Simulator setting; not the native token span.
    assert layout.page_stride_bytes == 116_928
    assert layout.native_pages == 147_357
    assert layout.usable_pages == 147_356
    assert layout.arena_bytes == 17_230_159_296
    assert layout.state_pages_per_request == 1
    assert [group.block_size for group in layout.groups] == [64] + [32] * 7
    assert layout.kv_bytes(16) == layout.kv_bytes(17) == layout.kv_bytes(32) == 935_424
    assert layout.kv_bytes(33) == 15 * layout.page_stride_bytes
    assert layout.kv_bytes(64) == 15 * layout.page_stride_bytes
    assert layout.kv_bytes(65) == 23 * layout.page_stride_bytes


def test_tail_allocation_and_preemption(layout):
    manager = make_manager(layout, 15)
    request = SimpleNamespace(id=1, num_computed_tokens=0, num_tokens_reached=16)
    assert manager.can_fit_full_sequence(request)
    assert len(manager.allocate_slots(request, 16)) == 9
    request.num_computed_tokens = 16
    assert manager.allocate_slots(request, 1) == []
    request.num_computed_tokens = 17
    assert manager.allocate_slots(request, 16) is None
    assert manager.npu_pool.used_blocks == 9
    manager.preempt(request)
    assert manager.is_free()
    request.num_computed_tokens = 0
    assert len(manager.allocate_slots(request, 17)) == 9
    manager.free(request)
    assert manager.is_free()


def test_sliding_window_recycles_pages_at_capacity(layout):
    manager = make_manager(layout, 39)
    request = SimpleNamespace(id=1, num_computed_tokens=0)
    assert manager.allocate_slots(request, 159) is not None
    request.num_computed_tokens = 159  # First full 32-token page is out of the next window.
    assert manager.allocate_slots(request, 2) is not None
    assert manager.npu_pool.used_blocks == 39  # 3 global + 7 × 5 SWA + 1 ring.
    assert manager.npu_used_bytes() == 39 * layout.page_stride_bytes
    manager.free(request)
    assert manager.is_free()


def test_long_chunk_and_workload_admission(layout, tmp_path):
    assert layout.peak_request_pages(8191) == 612
    assert layout.usable_pages >= 128 * 612

    # Approach a worst-case chunk with a nonaligned SWA start, then decode.
    manager = make_manager(layout, 612)
    request = SimpleNamespace(id=1, num_computed_tokens=0, num_tokens_reached=8191)
    assert manager.can_fit_full_sequence(request)
    for end in (2048, 4096, 6081, 8129, 8190, 8191):
        assert manager.allocate_slots(request, end - request.num_computed_tokens) is not None
        request.num_computed_tokens = end
        if end == 8129:
            assert manager.npu_pool.used_blocks == 612
    assert manager.npu_pool.used_blocks == 164
    manager.free(request)
    assert manager.is_free()

    workload = tmp_path / 'long.jsonl'
    workload.write_text('{"input_toks":8191,"output_toks":1}\n')
    assert validate_native_workload(workload, replace(layout, native_pages=613), False) == 1
    with pytest.raises(ValueError, match='612 group pages; 611 available'):
        validate_native_workload(workload, replace(layout, native_pages=612), False)


def make_request(request_id, tokens):
    return Request(request_id, 'test', tokens, tokens + 1, 0, 0, list(range(tokens)))


def test_rank_local_prefix_shares_pages_but_not_compressor_state(layout):
    manager = make_manager(layout, 48, caching=True)
    cold, warm = make_request(0, 129), make_request(1, 129)
    assert len(manager.allocate_slots(cold, 129)) == 39
    assert manager.get_computed_blocks(warm)[1] == 0  # No unfinished page is published.
    manager.cache_blocks(cold, 129)
    assert manager.get_computed_blocks(make_request(2, 128))[1] == 64
    assert make_manager(layout, 40, caching=True).get_computed_blocks(warm)[1] == 0

    hit, tokens, lower = manager.get_computed_blocks(warm)
    assert (tokens, lower) == (128, 0)
    assert sum(map(len, hit.pages)) == 30
    assert manager.can_fit_full_sequence(warm, hit, tokens, lower)
    blocker = manager.npu_pool.get_new_blocks(1)
    assert manager.allocate_slots(warm, 1, hit, tokens, lower) is None
    assert manager.npu_pool.used_blocks == 40
    assert all(page.ref_cnt == 1 for group in hit.pages for page in group)
    manager.npu_pool.free_blocks(blocker)

    assert len(manager.allocate_slots(warm, 1, hit, tokens, lower)) == 9
    assert manager.npu_pool.used_blocks == 48
    assert all(page.ref_cnt == 2 for group in hit.pages for page in group)
    manager.preempt(warm)

    manager.free(cold)
    assert manager.is_free()  # Cache entries survive as evictable pages.
    assert manager.npu_used_bytes() == 30 * layout.page_stride_bytes
    assert len(manager.allocate_slots(warm, 1, hit, tokens, lower)) == 9
    assert manager.npu_pool.used_blocks == 39
    assert all(page.ref_cnt == 1 for group in hit.pages for page in group)
    manager.preempt(warm)
    assert manager.is_free()
    assert manager.get_computed_blocks(warm)[1] == 128


def test_sparse_swa_retains_observed_junction(layout):
    manager = make_manager(layout, 256, caching=True)
    long, sibling = make_request(0, 321), make_request(1, 256)
    assert manager.allocate_slots(long, 321) is not None
    manager.cache_blocks(long, 321)
    manager.free(long)

    match, tokens, _ = manager.get_computed_blocks(sibling)
    assert tokens == 0 and match.shared_boundary == 192
    assert manager.allocate_slots(sibling, 256, match) is not None
    manager.cache_blocks(sibling, 256)
    manager.free(sibling)
    assert manager.get_computed_blocks(make_request(2, 193))[1] == 192


def test_shared_swa_cannot_be_recycled_until_last_reference(layout):
    manager = make_manager(layout, 48, caching=True)
    cold, warm = make_request(0, 129), make_request(1, 161)
    assert len(manager.allocate_slots(cold, 129)) == 39
    manager.cache_blocks(cold, 129)
    hit, tokens, lower = manager.get_computed_blocks(warm)
    assert tokens == 128
    assert len(manager.allocate_slots(warm, 31, hit, tokens, lower)) == 9
    warm.num_computed_tokens = 159

    first_swa_pages = [pages[0] for pages in hit.pages[1:]]
    assert manager.allocate_slots(warm, 2) is None
    assert all(page.ref_cnt == 2 for page in first_swa_pages)
    assert manager.npu_pool.used_blocks == 48

    manager.free(cold)
    assert len(manager.allocate_slots(warm, 2)) == 7
    assert all(page.ref_cnt == 0 for page in first_swa_pages)
    assert manager.npu_pool.used_blocks == 39
    manager.free(warm)
    assert manager.is_free()


def test_duplicate_pages_remain_cached_when_first_copy_is_evicted(layout):
    pool = make_manager(layout, 2, caching=True).npu_pool
    first, second = pool.get_new_blocks(2)
    pool.cache_full_blocks(['same', 'same'], [first, second], 0, 2)
    pool.free_blocks([first, second])
    assert pool.used_bytes() == 2 * layout.page_stride_bytes
    assert pool.get_new_blocks(1) == [first]
    assert pool.get_cached_block('same') is second
