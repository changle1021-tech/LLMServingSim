"""Request completion with overlapping pipeline microbatches."""
from unittest.mock import patch

import pytest

from serving.core.scheduler import Scheduler
from serving.core.spec_decode import AcceptanceModel


def make_scheduler(role, caching):
    return Scheduler(
        model="meta-llama/Llama-3.1-8B", node_id=0, instance_id=int(role == "decode"),
        max_num_seqs=2, max_num_batched_tokens=16, num_npus=2, tp_size=1, pp_size=2,
        npu_mem=12, cpu_mem=0, start_npu=4 if role == "decode" else 0, pd_type=role,
        fp=16, block_size=16, req_num=1, enable_prefix_caching=caching,
        enable_prefix_sharing=False, prefix_pool=None, prefix_storage=None,
        enable_chunked_prefill=True,
    )


def finish_batch(scheduler, batch, time):
    iteration = batch.batch_id + 1
    ranks = scheduler.num_npus * (2 if scheduler.pd_type == "prefill" else 1)
    assert scheduler.add_done(iteration, scheduler.start_npu, time) == (0, 0, [])
    return scheduler.add_done(iteration, scheduler.start_npu + ranks - 1, time)


@pytest.mark.parametrize("caching", [False, True])
def test_chunked_handoff_after_last_prefill_batch(caching):
    prefill = make_scheduler("prefill", caching)
    decode = make_scheduler("decode", caching)
    prefill.add_request([0, prefill.model, 17, 21, 0, 0, list(range(17)), list(range(17, 21))])
    first = prefill.schedule(0, prefill.start_npu)
    last = prefill.schedule(1, prefill.start_npu)
    req, = first.requests
    assert last.requests == [req]
    assert req.num_computed_tokens == 17
    with patch.object(prefill.kv, "cache_blocks", wraps=prefill.kv.cache_blocks) as cache:
        assert finish_batch(prefill, first, 2) == (16, 0, [])
        if caching:
            cache.assert_called_once_with(req, 16)
    assert req.ttft == -1
    assert req.id in prefill.kv.req_to_blocks
    assert finish_batch(prefill, last, 3) == (1, 1, [req])
    assert req.ttft == 3
    assert req.num_tokens_reached == 18
    assert req.id not in prefill.kv.req_to_blocks
    decode.add_decode(req)
    for time in (4, 5, 6):
        batch = decode.schedule(time, decode.start_npu)
        assert finish_batch(decode, batch, time + 1) == (0, 1, [req] if time == 6 else [])
    assert decode.done == [req]
    assert req.num_tokens_reached == req.output
    assert req.ttft == 3


def test_preempted_request_resumes_after_stale_prefill_drains():
    sched = make_scheduler("prefill", False)
    sched.add_request([0, sched.model, 17, 21, 0, 0])
    obsolete = sched.schedule(0, sched.start_npu)
    req = sched.running.pop()
    sched._preempt_request(req)
    assert not sched.has_schedulable_work(1)
    assert sched.schedule(1, sched.start_npu) is None
    assert finish_batch(sched, obsolete, 2) == (0, 0, [])
    assert sched.has_schedulable_work(2)
    replacement = sched.schedule(2, sched.start_npu)
    assert replacement.requests == [req]
    assert finish_batch(sched, replacement, 3) == (16, 0, [])
    assert req.ttft == -1


def test_rejected_drafts_are_excluded_from_completed_kv():
    sched = make_scheduler(None, True)
    sched.spec = AcceptanceModel(num_speculative_tokens=2, acceptance_rate=0)
    sched.add_request([0, sched.model, 17, 21, 0, 0, list(range(17)), list(range(17, 21))])
    first = sched.schedule(0, sched.start_npu)
    last = sched.schedule(1, sched.start_npu)
    req, = first.requests
    assert last.scheduled_tokens[req.id] == 1
    assert finish_batch(sched, first, 2) == (16, 0, [])
    assert finish_batch(sched, last, 3) == (1, 1, [])
    verify = sched.schedule(4, sched.start_npu)
    assert verify.spec_scheduled[req.id] == 2
    with patch.object(sched.kv, "cache_blocks", wraps=sched.kv.cache_blocks) as cache:
        assert finish_batch(sched, verify, 5) == (0, 1, [])
        cache.assert_called_once_with(req, 18)
    assert req.num_computed_tokens == 18
