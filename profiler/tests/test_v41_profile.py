"""CPU contract tests for representative acquisition and full-stack trace replay."""

import json
import sqlite3
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from profiler import __main__ as cli
from profiler.core import v41_profile as profile
from profiler.core.bundle_metadata import read_bundle, update_bundle, write_tp
from profiler.core.config import load_architecture
from profiler.core.hooks.batch import Shot
from profiler.core.hooks.capture_scope_contract import contexts_from_architecture
from profiler.core.hooks.v41_grid import ScheduledCapture
from profiler.core.moe_deployment import MoeTarget
from profiler.core.v41_tables import bindings, captured_times, role_record
from serving.core import trace_generator as trace
from serving.core.request import Batch, Request
from serving.core.utils import get_config, get_source_config

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
CONFIG = get_source_config(MODEL)
ARCH = Path(__file__).resolve().parents[1] / "models/deepseek_v41.yaml"
SHOTS = (Shot.attention(16, 0, 0, 0), Shot.attention(0, 0, 1, 16),
         Shot.attention(16, 0, 1, 16))


def test_disjoint_target_calls_and_raw_kernel():
    metadata = [dict(id=i, parent=p, module_id=m) for i, (p, m) in enumerate(
        [(None, 1), (0, 2), (1, 8), (0, 3), (3, 9), (3, 10)])]
    calls = [dict(id=i, canonical="mhc" if i in (2, 4, 5) else None, union_us=i)
             for i in range(6)]
    events = [dict(call=i, claims=[dict(canonical=name)], duration_ns=2000)
              for i, name in [(2, "mhc"), (4, "mhc"), (5, "mhc"), (0, "engram_lookup")]]
    result = dict(metadata=dict(calls=metadata), per_call=calls, activity_ledger=events)
    args = (result, {2: 0, 3: 20}, 20, {"mhc": ["pre", "post"]}, {"engram_lookup": "lookup"})
    assert captured_times(*args) == {"pre": 4, "post": 5, "lookup": 2}
    events[-1]["claims"].append(dict(canonical="other"))
    with pytest.raises(ValueError, match="Overlapping"):
        captured_times(*args)


def test_native_schedule_checks_mixed_histories_and_releases(monkeypatch):
    import sys
    from collections import deque
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=lambda **kw: kw))
    waiting = deque()
    scheduler = SimpleNamespace(running=[], max_num_scheduled_tokens=8)

    def add(rid, prompt, params):
        key = "internal-" + rid
        waiting.append(SimpleNamespace(request_id=key, length=len(prompt["prompt_token_ids"]),
                                       num_computed_tokens=0))
        return key

    def schedule():
        new = list(waiting)
        waiting.clear()
        cached = list(scheduler.running)
        scheduler.running.extend(new)
        before = [r.num_computed_tokens for r in cached]
        budget = scheduler.max_num_scheduled_tokens
        sizes = {}
        for r in scheduler.running:
            size = min(budget, max(1, r.length - r.num_computed_tokens))
            sizes[r.request_id] = size
            r.num_computed_tokens += size
            budget -= size
        return SimpleNamespace(num_scheduled_tokens=sizes,
                               scheduled_cached_reqs=SimpleNamespace(
                                   req_ids=[r.request_id for r in cached], num_computed_tokens=before),
                               scheduled_new_reqs=[SimpleNamespace(req_id=r.request_id, num_computed_tokens=0)
                                                   for r in new])
    scheduler.schedule = schedule
    capture = object.__new__(ScheduledCapture)
    capture.ids = count()
    capture.text_vocab_end = 4096
    capture.scheduler = scheduler
    capture.engine = SimpleNamespace(add_request=add, step=lambda: scheduler.schedule(), abort_request=Mock())
    shot = Shot.attention_batch([(2, 13), (1, 0)], 2, 11)
    with capture.query(shot) as fire:
        fire()
    capture.engine.abort_request.assert_called_once_with(["0", "1", "2", "3"])


def _fixture_moe_table(tp, args):
    from profiler.core.metadata_names import EAGER_ATTRIBUTION, MOE_CONDITIONING_POLICY
    from profiler.core.moe_profile import MeasurementStore, fingerprint, points_for, point_key
    text = CONFIG["text_config"]
    h, width = text["hidden_size"], text["moe_intermediate_size"]
    experts = text["n_routed_experts"]
    parallel = dict(tp_size=1, tp_rank=0, pcp_size=1, pcp_rank=0, dp_size=1, dp_rank=0,
                    ep_size=1, ep_rank=0, sp_size=1, use_ep=False, enable_eplb=False,
                    all2all_backend="allgather_reducescatter")
    geometry = dict(hidden_dim=h, intermediate_size=width, global_experts=experts, local_experts=experts,
                    global_top_k=text["num_experts_per_tok"], expert_parallel_config=parallel,
                    input_dtype="torch.bfloat16", activation="silu", expert_map=None)
    region = dict(geometry, schema="native-live-expert-region", backend="fixture", expert_class="fixture",
                  quant_method="fixture", weight_layout="live_processed_native", routing="external")
    contract = dict(geometry, model=MODEL, hardware=args.hardware, variant=args.effective_variant,
        schema="moe-components", target=vars(MoeTarget(1, 1, 1, 0)), modes=["eager"],
        components=["gate_routing", "experts", "wrapper"], expert_region=region, placement="linear",
        gate_hidden_dim=h, expert_hidden_dim=h, expert_intermediate_size=width,
        gate_weight_bytes=h*experts*2, wrapper_weight_bytes=2, expert_bank_bytes=2, expert_weight_bytes=2,
        native_capabilities=dict.fromkeys(["deferred", "has_bias", "lora", "eplb", "redundant_experts",
                                            "input_weighted", "fused_shared_gate"], False),
        skip_final_all_reduce=False, topk_ids_dtype="torch.int32", topk_weights_dtype="torch.float32",
        local_execution=dict(prepare="included_in_experts", finalize="included_in_experts"),
        expert_sampling=dict(axes=["tokens", "activated_experts", "local_assignments"], grid_factor=2),
        maximum_expert_tokens=32, local_token_budget=32, protocol=dict(rounds=1, iterations=1),
        gate_routing_boundary="projection_and_routing", eager_attribution=EAGER_ATTRIBUTION,
        expert_conditioning=dict(schema=MOE_CONDITIONING_POLICY, quality_relative_tolerance=0.05),
        wrapper_boundary="native_parent_excluding_gate_router_and_routed_kernel",
        wrapper_overlap="sum_of_unique_cuda_activity_durations", expert_output_reference="independent_eager_clone",
        native_method_reference="exact_output_at_each_routing_stimulus")
    points = list(points_for(contract))
    contract["point_plan_sha256"] = fingerprint(points)
    store = MeasurementStore(tp / "moe_components", contract, points)
    try:
        for point in points:
            us = {"experts": 0.023, "gate_routing": 0.017, "wrapper": 0.019}[point["component"]]
            store.rows[point_key(point), 0] = dict(result=dict(per_forward_us=[us],
                                                    conditioning_control=dict(per_forward_us=[us])))
        assert store.publish()["complete"]
    finally:
        store.close()


def _fixture_stack(arch_path, args, index, groups, cache, stage):
    tp = stage / "tp1"
    facts = dict(attention_max_kv=64, engine_kwargs=dict(max_num_batched_tokens=34, max_num_seqs=2))
    if groups == ("moe",):
        _fixture_moe_table(tp, args)
        write_tp(tp, "v41_moe_stack", facts)
        return
    arch = load_architecture(arch_path)
    for group in groups:
        local, shared = bindings(CONFIG, arch, index, group)
        keys = list(shared.values()) + [key for values in local.values() for key in values]
        catalog = profile.CATEGORY_BY_NAME[group]().catalog_slice(arch)
        identity = profile._identity(args, ARCH, catalog, contexts_from_architecture(arch))
        directory = cache / group
        directory.mkdir(exist_ok=True, parents=True)
        shots = SHOTS if group == "attention" else (Shot.per_sequence(1),)
        with sqlite3.connect(directory / f"layer-{index}.sqlite") as db:
            db.execute("CREATE TABLE samples (identity TEXT, shot TEXT, times TEXT)")
            db.execute("CREATE TABLE current_grid (shot TEXT)")
            for phase, shot in enumerate(shots):
                key = json.dumps(shot.as_dict())
                timings = {k: 100 * (phase + 1) + index + (0.5 if k.endswith(".post_attn") else 0)
                           for k in keys}
                db.execute("INSERT INTO current_grid VALUES (?)", (key,))
                db.execute("INSERT INTO samples VALUES (?,?,?)",
                           (profile._sample_key(identity, facts), key, json.dumps(timings)))
        write_tp(tp, f"v41_{group}_stack_{index}", facts)


@pytest.mark.parametrize("incremental", [False, True], ids=["profile", "slices"])
def test_standard_commands_to_trace(tmp_path, monkeypatch, incremental):
    from profiler.core.config import variant_root
    args = cli._build_profile_args(cli.build_parser().parse_args(
        ["profile", MODEL, "--hardware", "H100"]), MODEL, ARCH.stem, CONFIG)
    root = variant_root(tmp_path, args)
    update_bundle(root, lambda m: m.update(synthetic=True))
    (root / "reference").write_text("original")
    monkeypatch.setattr(profile, "_cache_directory", lambda work, *unused: work / "samples")
    monkeypatch.setattr(profile, "_collect_stack", _fixture_stack)
    identity = profile._identity
    monkeypatch.setattr(profile, "_identity", lambda *a: identity(*a, runtime_versions=dict(torch="test", vllm="test")))
    monkeypatch.setattr(trace, "_variant_root", lambda *a: root)
    monkeypatch.setattr(trace, "_perf_db_cache", {})
    common = [MODEL, "--hardware", "H100", "--out-root", str(tmp_path)]
    if incremental:
        for group in profile.GROUPS:
            assert cli.main(["slice", *common, "--tp-refresh", "1", "--group", group]) == 0
            if group != "moe":
                assert (root / "reference").read_text() == "original"
                pending, = root.parent.glob(".*/pending")
                assert read_bundle(pending)["v41_complete"] is False
    else:
        assert cli.main(["profile", *common]) == 0
    assert not (root / "reference").exists()
    assert list(root.parent.glob(".*/synthetic-*/**/reference"))
    meta = read_bundle(root)
    assert meta["v41_roles"] == role_record(get_config(MODEL))
    assert meta["v41_complete"] and meta["synthetic"] is False
    assert set(meta["v41_measured_groups"]) == set(profile.GROUPS)

    reps = meta["v41_roles"]["representatives"]
    for phase, shot in enumerate(SHOTS):
        qs, hs = map(list, zip(*shot.requests))
        n = shot.n_prefill
        batch = Batch(0, MODEL, sum(qs), sum(hs), qs, hs, n, len(qs)-n, qs[:n], hs[:n], hs[n:], 0, 0)
        for i, (q, h) in enumerate(shot.requests):
            batch.requests.append(Request(i, MODEL, h+q if i < n else h, h+q+1, 0, 0))
        rows = trace.generate_trace(batch, "H100", 1, 1, 1, 1, block_mode_on=True, inputs_root=str(tmp_path),
                                    placement={"default": {"weights": "LOCAL"}, "layer": {}}).rows
        def times(name):
            return [int(row[1]) for row in rows if row[0] == name]
        assert times("indexer_attention") == [1000 * ((phase+1)*100+r) for r in reps]
        assert times("engram_lookup") == [215000]
        expected = []
        for r in reps:
            if r not in (0, 1, 14):
                expected.append(1000 * (100+r))
            expected.append(1000 * (100+r) + 500)
        assert times("mhc_shifted_post_pre") == expected
        for name, value in [("moe_experts", 23), ("moe_gate_routing", 17), ("moe_wrapper", 19)]:
            assert times(name) == [value] * len(reps)

    before = (root / "meta.yaml").read_bytes()
    def interrupt(*args):
        raise RuntimeError("interrupted")
    monkeypatch.setattr(profile, "_collect_stack", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        cli.main(["slice", MODEL, "--hardware", "H100", "--tp-refresh", "1",
                  "--group", "dense", "--force", "--out-root", str(tmp_path)])
    assert (root / "meta.yaml").read_bytes() == before
    (root / "tp1" / "dense.csv").write_text("changed")
    trace._perf_db_cache.clear()
    with pytest.raises(ValueError, match="Incomplete or changed"):
        trace._load_perf_db("H100", MODEL, args.effective_variant, {1}, ARCH.stem, CONFIG)


def test_profile_dispatch_and_degree_guard(monkeypatch):
    run = Mock()
    monkeypatch.setattr(profile, "run", run)
    assert cli.main(["profile", MODEL, "--hardware", "H100"]) == 0
    args, arch_path, _ = run.call_args.args
    assert arch_path.stem == ARCH.stem
    with pytest.raises(ValueError, match="TP1/DP1/EP1"):
        profile.validate(args, profile.GROUPS, [1, 2])
