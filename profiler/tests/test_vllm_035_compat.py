"""CPU unit tests for vLLM 0.35.0 compatibility across patches, profiler, bench, and serving."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import enum
import importlib.util
import inspect
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("scale_pack,dtype", [(1, "torch.uint8"), (4, "torch.int32")])
def test_kimi_mxfp4_layout_admits_native_scale_packing(scale_pack, dtype):
    from profiler.core.hooks.runtime_admission import HybridResidualProfile
    from profiler.core.stack import expert_top_k
    from serving.core.memory_model import packed_expert_shapes

    config = json.loads((REPO_ROOT / "configs/model/moonshotai/Kimi-K3.json").read_text())
    model = config["text_config"]
    experts, hidden, intermediate = (model[key] for key in (
        "num_experts", "routed_expert_hidden_size", "moe_intermediate_size"))
    vocab_shape = [model["vocab_size"], model["hidden_size"]]
    facts = dict(parallel=[1, 1, 1, 1], enforce_eager=True, model_dtype="torch.bfloat16",
        input_id_dtype="torch.int32", logits_dtype="torch.bfloat16", head_embedding_alias=False,
        ordinary_linear_method="UnquantizedLinearMethod", ordinary_weight_dtype="torch.bfloat16",
        norm_dtype="torch.bfloat16", embedding_shape=vocab_shape, head_shape=vocab_shape,
        moe_backend_configured="auto",
        moe_geometry=[model["hidden_size"], hidden, intermediate, experts,
                      expert_top_k(model), model["num_shared_experts"]],
        moe_activation=["situ", model["activation_situ_beta"], model["activation_situ_linear_beta"]],
        moe_scale_aliases_kernel=True, moe_shared_transform_bias_aliases=True,
        moe_router_weight_logits_bias_dtypes=["torch.bfloat16", "torch.float32", "torch.float32"])
    # Include a backend that rounds the allocation up from the source width.
    if scale_pack == 1:
        hidden += 32
        facts["moe_allocated_geometry"] = [experts, hidden, intermediate]
    shapes = packed_expert_shapes(experts, hidden, intermediate, weight_pack=2,
                                  scale_group_size=32, scales_per_element=scale_pack)
    for key, shape in shapes.items():
        facts[f"moe_{key}_shape_dtype"] = [list(shape), dtype if key.startswith("s") else "torch.uint8"]
    stack = [SimpleNamespace(attn=None, mlp="moe")]

    HybridResidualProfile.validate_layout(config, facts, stack)
    facts["moe_s2_shape_dtype"][0][-1] -= 1
    with pytest.raises(ValueError, match="cannot hold its allocated data: s2"):
        HybridResidualProfile.validate_layout(config, facts, stack)


@pytest.mark.parametrize("decode_norm,extra_bytes", [(None, 4), ([[2], "torch.float32"], 8)])
def test_kimi_kda_decode_sizes_optional_native_buffers(decode_norm, extra_bytes):
    from serving.core.component_sizes import HybridResidualSizes

    config = (REPO_ROOT / "configs/model/moonshotai/Kimi-K3.json").read_text()
    facts = dict(embedding_shape=[json.loads(config)["text_config"]["vocab_size"]],
        kda_conv_shape_dtype=[[8], "torch.float32"], kda_A_log_shape_dtype=[[2], "torch.float32"],
        kda_dt_bias_shape_dtype=[[4], "torch.float32"], kda_norm_shape_dtype=[[2], "torch.bfloat16"],
        kda_decode_norm_shape_dtype=decode_norm)
    adapter = HybridResidualSizes(config, json.dumps(dict(facts=facts)), 8, requests=((1, 1, False),))
    assert adapter.sizes("kda_core", 1)[1] == 56 + extra_bytes


def test_moe_experts_accept_vllm_035_padded_standard():
    from profiler.core.hooks.moe_expert_region import supports_standard_activation

    class Format(enum.Enum):
        STANDARD = "standard"
        PADDED_STANDARD = "padded_standard"
        BATCHED = "batched_experts"

        def is_superset(self, other):
            return self == other or (self == Format.PADDED_STANDARD and other == Format.STANDARD)

    assert supports_standard_activation(SimpleNamespace(activation_format=lambda: Format.PADDED_STANDARD),
                                        Format.STANDARD)
    assert not supports_standard_activation(SimpleNamespace(activation_format=lambda: Format.BATCHED),
                                            Format.STANDARD)
    assert supports_standard_activation(SimpleNamespace(activation_format=lambda: "standard"), "standard")
    assert not supports_standard_activation(SimpleNamespace(activation_format=lambda: "batched"), "standard")


def test_minimax_prefix_materializes_legacy_schedules():
    from profiler.core.config import read_model_config
    from profiler.core.stack import materialize_prefix, resolve_stack

    source = read_model_config(REPO_ROOT / "configs/model/MiniMaxAI/MiniMax-M3.json")
    original = source["text_config"]
    result = materialize_prefix(source, {"num_hidden_layers": 4})
    backbone = result["text_config"]

    assert backbone["num_hidden_layers"] == 4
    assert backbone["moe_layer_freq"] == [0, 0, 0, 1]
    for key in ("sparse_attention_freq", "sparse_disable_index_value"):
        assert backbone["sparse_attention_config"][key] == [0, 0, 0, 1]
        assert len(original["sparse_attention_config"][key]) == original["num_hidden_layers"]
    assert resolve_stack(result) == resolve_stack(source, prefix_layers=4)


def _load_script_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Source patches (scripts/patches/)
# ---------------------------------------------------------------------------

def test_v41_replay_patch_handles_stacks_without_compressed_kv(tmp_path):
    mod = _load_script_module("scripts/patches/vllm_v41_empty_kv_sources.py", "vllm_v41_replay_patch_test")
    path = tmp_path / "model.py"
    path.write_text("def cut(self, config):\n    cut = max(config.kv_source_layer_ids)\n    return cut\n")
    mod.patch_path(path)
    patched = path.read_text()
    mod.patch_path(path)
    assert path.read_text() == patched
    namespace = {}
    exec(compile(patched, str(path), "exec"), namespace)
    model = SimpleNamespace(end_layer=4)
    assert namespace["cut"](model, SimpleNamespace(kv_source_layer_ids=[])) == 4
    assert namespace["cut"](model, SimpleNamespace(kv_source_layer_ids=[1, 2])) == 2


def test_step_shape_patch_supports_mrv2_only_v035_tree(tmp_path):
    mod = _load_script_module("scripts/patches/vllm_step_shape_log.py", "vllm_step_shape_log_test")
    v2 = tmp_path / "v1" / "worker" / "gpu" / "model_runner.py"
    v2.parent.mkdir(parents=True)
    v2.write_text(
        "class GPUModelRunner:\n"
        "    def execute_model(\n"
        "        self,\n"
        "        scheduler_output,\n"
        "    ):\n"
        "        return None\n"
    )
    # vLLM 0.35.0 omits v1/worker/gpu_model_runner.py (MRV1 removed in PR #63373).
    assert mod.patch_root(tmp_path) == 0
    assert mod.MARK in v2.read_text()
    # Idempotent second pass.
    assert mod.patch_root(tmp_path) == 0


def test_step_shape_patch_supports_legacy_dual_runners_and_fails_missing_v2(tmp_path):
    mod = _load_script_module("scripts/patches/vllm_step_shape_log.py", "vllm_step_shape_log_test2")
    assert mod.patch_root(tmp_path) == 1

    v1 = tmp_path / "v1" / "worker" / "gpu_model_runner.py"
    v2 = tmp_path / "v1" / "worker" / "gpu" / "model_runner.py"
    v1.parent.mkdir(parents=True)
    v2.parent.mkdir(parents=True)
    sample = "class GPUModelRunner:\n    def execute_model(self, scheduler_output):\n        return None\n"
    v1.write_text(sample)
    v2.write_text(sample)
    assert mod.patch_root(tmp_path) == 0
    assert mod.MARK in v1.read_text()
    assert mod.MARK in v2.read_text()

    # Missing execute_model anchor must fail rather than silently succeed.
    bad_root = tmp_path / "bad"
    bad_v2 = bad_root / "v1" / "worker" / "gpu" / "model_runner.py"
    bad_v2.parent.mkdir(parents=True)
    bad_v2.write_text("class GPUModelRunner:\n    pass\n")
    assert mod.patch_root(bad_root) == 1


def test_m3_mtp_patch_handles_collision_upstream_fix_and_unknown_anchor(tmp_path):
    mod = _load_script_module("scripts/patches/vllm_m3_mtp_layer_name.py", "vllm_m3_mtp_test")

    colliding = tmp_path / "colliding.py"
    colliding.write_text(
        'self.model = MiniMaxM3MultiTokenPredictor(\n'
        '    vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))\n'
    )
    assert mod.patch_path(colliding) == 0
    assert mod.NEW in colliding.read_text()
    assert mod.patch_path(colliding) == 0

    upstream_fixed = tmp_path / "upstream_fixed.py"
    upstream_fixed.write_text(
        'self.model = MiniMaxM3MultiTokenPredictor(\n'
        '    vllm_config=vllm_config, prefix=maybe_prefix(prefix, "mtp"))\n'
    )
    assert mod.patch_path(upstream_fixed) == 0
    assert 'maybe_prefix(prefix, "mtp")' in upstream_fixed.read_text()

    unexpected = tmp_path / "unexpected.py"
    unexpected.write_text("class MiniMaxM3MTP:\n    pass\n")
    assert mod.patch_path(unexpected) == 1


def test_moe_activated_log_patch(tmp_path):
    mod = _load_script_module("scripts/patches/vllm_moe_activated_log.py", "vllm_moe_log_test")
    router = tmp_path / "fused_moe_router.py"
    router.write_text(
        "class FusedMoERouter:\n"
        "    def select_experts(\n"
        "        self,\n"
        "        hidden_states,\n"
        "        router_logits,\n"
        "    ):\n"
        "        return self._compute_routing(hidden_states, router_logits)\n"
    )
    status = mod.patch_file(router)
    assert status.startswith("patched ")
    assert mod.MARK in router.read_text()
    assert mod.patch_file(router) == "already patched"


# ---------------------------------------------------------------------------
# Profiler hooks: mamba_cache_mode removal, MRV2, V4.1, extensible KV cache
# ---------------------------------------------------------------------------

def test_effective_mamba_cache_mode_v031_and_v035():
    from profiler.core.hooks.cache_pages import effective_mamba_cache_mode

    # vLLM 0.35 (PR #63830): CacheConfig has no mamba_cache_mode attribute.
    assert effective_mamba_cache_mode(SimpleNamespace(enable_prefix_caching=False)) == "none"
    assert effective_mamba_cache_mode(SimpleNamespace(enable_prefix_caching=True)) == "align"

    # Legacy vLLM 0.31: explicit mamba_cache_mode is preserved verbatim.
    assert effective_mamba_cache_mode(
        SimpleNamespace(enable_prefix_caching=False, mamba_cache_mode="all")
    ) == "all"
    assert effective_mamba_cache_mode(
        SimpleNamespace(enable_prefix_caching=True, mamba_cache_mode="none")
    ) == "none"


@pytest.mark.parametrize("native_group", [False, True], ids=["legacy-group", "vllm-0.35-group"])
def test_allocate_shot_blocks_and_recurrent_guard_without_mamba_cache_mode(monkeypatch, native_group):
    from profiler.core.hooks.batch import Shot, _kv_group_block_sizes
    from profiler.core.hooks.cache_pages import allocate_shot_blocks
    from profiler.core.hooks.recurrent_metadata import RecurrentMetadataGuard

    class FakeCircularBufferSpec:
        pass

    class FakeUniformTypeKVCacheSpecs:
        def __init__(self, kv_cache_specs):
            self.kv_cache_specs = kv_cache_specs

    class FakeMambaSpec:
        def __init__(self, block_size=64, num_speculative_blocks=0):
            self.block_size = block_size
            self.num_speculative_blocks = num_speculative_blocks

    kv_mod = ModuleType("vllm.v1.kv_cache_interface")
    kv_mod.MambaSpec = FakeMambaSpec
    if not native_group:
        kv_mod.CircularBufferSpec = FakeCircularBufferSpec
        kv_mod.UniformTypeKVCacheSpecs = FakeUniformTypeKVCacheSpecs
    v1_mod = ModuleType("vllm.v1")
    v1_mod.kv_cache_interface = kv_mod
    vllm_mod = ModuleType("vllm")
    vllm_mod.v1 = v1_mod

    monkeypatch.setitem(sys.modules, "vllm", vllm_mod)
    monkeypatch.setitem(sys.modules, "vllm.v1", v1_mod)
    monkeypatch.setitem(sys.modules, "vllm.v1.kv_cache_interface", kv_mod)

    layer = "model.layers.0.linear_attn"
    if native_group:
        spec = FakeMambaSpec(block_size=64)
        del spec.num_speculative_blocks
        group = SimpleNamespace(
            kv_cache_specs={layer: spec},
            block_size=64,
            max_num_blocks_per_req=lambda config, max_len: 2,
        )
    else:
        spec = FakeMambaSpec(block_size=64, num_speculative_blocks=1)
        group = SimpleNamespace(kv_cache_spec=spec, layer_names=[layer])
    kv_cache_config = SimpleNamespace(kv_cache_groups=[group], num_blocks=32)

    # Prefix caching off (standard profiler boot on vLLM 0.35): allocates 1 + spec blocks.
    runner_off = SimpleNamespace(
        kv_cache_config=kv_cache_config,
        vllm_config=SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=False)),
    )
    shot = Shot.linear_attention(prefill_tokens=128, n_decode=2)
    assert _kv_group_block_sizes(runner_off) == [64]
    alloc = allocate_shot_blocks(shot, runner_off)
    assert [len(req[0]) for req in alloc] == [2, 2, 2]
    guard = RecurrentMetadataGuard(runner_off, shot)
    assert list(guard.layer_group) == [layer]

    # Prefix caching on on vLLM 0.35: fails closed as align mode.
    runner_on = SimpleNamespace(
        kv_cache_config=kv_cache_config,
        vllm_config=SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=True)),
    )
    with pytest.raises(ValueError, match="Unsupported synthetic Mamba state cache mode: align"):
        allocate_shot_blocks(shot, runner_on)
    with pytest.raises(ValueError, match="Unsupported synthetic Mamba state cache mode: align"):
        RecurrentMetadataGuard(runner_on, shot)


def test_verify_builder_outputs_accepts_positional_metadata(monkeypatch):
    from profiler.core.hooks import skew_measurement

    metadata = object()
    requests = ((8, 0),)
    checked = []
    monkeypatch.setattr(
        skew_measurement, "_verify_request_geometry",
        lambda common, shot: checked.append((common, shot)),
    )

    class Builder:
        def build(self, common_prefix_len, common_attn_metadata):
            assert common_prefix_len == 0
            assert common_attn_metadata is metadata
            return object()

    builder = Builder()
    group = SimpleNamespace(layer_names=["attention"], metadata_builders=[builder])
    runner = SimpleNamespace(attn_groups=[[group]])
    with skew_measurement._verified_builder_outputs(runner, requests, set()) as outputs:
        positional = builder.build(0, metadata)
        keyword = builder.build(common_prefix_len=0, common_attn_metadata=metadata)
        assert outputs == {id(positional): positional, id(keyword): keyword}
    assert checked == [(metadata, requests), (metadata, requests)]
    assert "build" not in vars(builder)


def test_v41_child_does_not_force_removed_mrv1():
    from profiler.core import v41_profile

    src = inspect.getsource(v41_profile._child)
    assert "VLLM_USE_V2_MODEL_RUNNER" not in src


def test_sampling_runtime_mrv2_tuple_and_direct_support():
    from profiler.core.hooks.sampling_runtime import _attention_support, _runner_identity

    class Support(enum.Enum):
        NEVER = 0
        UNIFORM_SINGLE_TOKEN_DECODE = 1
        UNIFORM_BATCH = 2
        ALWAYS = 3

    FakeMRV2 = type("GPUModelRunner", (), {"__module__": "vllm.v1.worker.gpu.model_runner"})
    builder = SimpleNamespace(get_cudagraph_support=lambda cfg, spec: Support.ALWAYS)
    group = SimpleNamespace(get_metadata_builder=lambda i: builder, kv_cache_spec=object())

    runner_tuple = FakeMRV2()
    runner_tuple.attn_groups = [[group]]
    runner_tuple.vllm_config = object()
    runner_tuple.model_state = SimpleNamespace(
        get_additional_cg_support=lambda: (Support.UNIFORM_BATCH, "reason")
    )
    assert _runner_identity(runner_tuple) == "v2"
    assert _attention_support(runner_tuple, "v2") == "UNIFORM_BATCH"

    runner_direct = FakeMRV2()
    runner_direct.attn_groups = [[group]]
    runner_direct.vllm_config = object()
    runner_direct.model_state = SimpleNamespace(
        get_additional_cg_support=lambda: Support.UNIFORM_SINGLE_TOKEN_DECODE
    )
    assert _attention_support(runner_direct, "v2") == "UNIFORM_SINGLE_TOKEN_DECODE"


def test_extensible_kv_cache_policy_v035_vs_v031(monkeypatch):
    from profiler.core.config import (
        apply_extensible_kv_cache_policy,
        supports_extensible_kv_cache,
    )

    @dataclass
    class CacheConfigV035:
        block_size: int = 64
        enable_extensible_kv_cache: bool | None = None

    @dataclass
    class CacheConfigV031:
        block_size: int = 16

    cfg_mod = ModuleType("vllm.config")
    vllm_mod = ModuleType("vllm")
    vllm_mod.config = cfg_mod
    monkeypatch.setitem(sys.modules, "vllm", vllm_mod)
    monkeypatch.setitem(sys.modules, "vllm.config", cfg_mod)

    # Simulated vLLM 0.35: profiler opts out by default; bench leaves unset.
    cfg_mod.CacheConfig = CacheConfigV035
    assert supports_extensible_kv_cache() is True
    prof_kwargs = {}
    apply_extensible_kv_cache_policy(prof_kwargs, explicit=None, default=False)
    assert prof_kwargs == {"enable_extensible_kv_cache": False}

    prof_explicit = {}
    apply_extensible_kv_cache_policy(prof_explicit, explicit=True, default=False)
    assert prof_explicit == {"enable_extensible_kv_cache": True}

    bench_kwargs = {}
    apply_extensible_kv_cache_policy(bench_kwargs, explicit=None, default=None)
    assert bench_kwargs == {}

    bench_opt_out = {}
    apply_extensible_kv_cache_policy(bench_opt_out, explicit=False, default=None)
    assert bench_opt_out == {"enable_extensible_kv_cache": False}

    # Simulated vLLM 0.31: default=False and explicit=False are no-ops; explicit=True fails.
    cfg_mod.CacheConfig = CacheConfigV031
    assert supports_extensible_kv_cache() is False
    old_kwargs = {}
    apply_extensible_kv_cache_policy(old_kwargs, explicit=None, default=False)
    assert old_kwargs == {}
    apply_extensible_kv_cache_policy(old_kwargs, explicit=False, default=False)
    assert old_kwargs == {}
    with pytest.raises(ValueError, match="enable_extensible_kv_cache"):
        apply_extensible_kv_cache_policy({}, explicit=True, default=None)


def test_profiler_cli_and_sampling_defaults_to_mrv2():
    from profiler import __main__ as prof_cli
    from profiler.core.config import ProfileArgs
    from profiler.core.sampling import resolve_sampling

    parser = prof_cli.build_parser()
    ns = parser.parse_args([
        "profile", "meta-llama/Llama-3.1-8B", "--hardware", "H100",
        "--no-enable-extensible-kv-cache",
    ])
    assert ns.enable_extensible_kv_cache is False
    ns_default = parser.parse_args(["profile", "meta-llama/Llama-3.1-8B", "--hardware", "H100"])
    assert ns_default.enable_extensible_kv_cache is None

    args = ProfileArgs(
        architecture="llama", model="meta-llama/Llama-3.1-8B", hardware="H100",
        model_config={"model_type": "llama", "torch_dtype": "bfloat16"},
    )
    limits = SimpleNamespace(
        max_num_seqs=64, max_num_batched_tokens=2048, block_size=64,
        max_model_len=8192, sampling_runtime={},
    )
    plan = resolve_sampling(args, limits, tp=1)
    assert plan.graphs[1].runner == "v2"


# ---------------------------------------------------------------------------
# Bench, multi-node bench, spec decode, serving, and WebUI
# ---------------------------------------------------------------------------

def test_bench_and_multinode_cli_v035_cache_flags():
    from bench.core import runner as bench_runner
    from bench_multinode.core import runner_multinode as multi_runner

    for mod in (bench_runner, multi_runner):
        parser = argparse.ArgumentParser()
        mod.register_args(parser)
        ns = parser.parse_args([
            "--model", "meta-llama/Llama-3.1-8B",
            "--dataset", "workloads/sharegpt-llama-3.1-8b-300-sps10.jsonl",
            "--output-dir", "/tmp/bench-test",
            "--block-size", "16",
            "--gpu-memory-utilization", "0.85",
            "--no-enable-extensible-kv-cache",
        ])
        assert ns.block_size == 16
        assert ns.gpu_memory_utilization == pytest.approx(0.85)
        assert ns.enable_extensible_kv_cache is False

        with pytest.raises(SystemExit):
            parser.parse_args([
                "--model", "m", "--dataset", "d", "--output-dir", "o",
                "--gpu-memory-utilization", "1.5",
            ])

        engine = SimpleNamespace(
            vllm_config=SimpleNamespace(
                cache_config=SimpleNamespace(
                    num_gpu_blocks=100,
                    num_cpu_blocks=0,
                    block_size=64,
                    gpu_memory_utilization=None,
                    enable_extensible_kv_cache=True,
                    enable_prefix_caching=True,
                    kv_cache_memory_bytes=None,
                )
            )
        )
        facts = mod._kv_cache_facts(engine)
        assert facts["block_size"] == 64
        assert facts["enable_extensible_kv_cache"] is True
        assert facts["num_kv_tokens"] == 6400


def test_spec_decode_handles_method_and_property_dynamic_flag():
    from bench.core.spec_decode import resolved_variable_draft

    method_cfg = SimpleNamespace(
        uses_dynamic_speculative_decoding=lambda: True,
        method="eagle3",
        enable_adaptive_verification=False,
    )
    assert resolved_variable_draft(method_cfg) is not None

    prop_cfg = SimpleNamespace(
        uses_dynamic_speculative_decoding=True,
        method="eagle3",
        enable_adaptive_verification=False,
    )
    assert resolved_variable_draft(prop_cfg) is not None

    fixed_cfg = SimpleNamespace(
        uses_dynamic_speculative_decoding=False,
        method="mtp",
        enable_adaptive_verification=False,
    )
    assert resolved_variable_draft(fixed_cfg) is None


def test_scheduler_honors_explicit_mrv2_for_moe_pp():
    from serving.core.scheduler import Scheduler

    common = dict(
        model="Qwen/Qwen3-30B-A3B-Instruct-2507",
        node_id=0,
        instance_id=0,
        max_num_seqs=64,
        max_num_batched_tokens=2048,
        num_npus=4,
        tp_size=2,
        pp_size=2,
        npu_mem=96,
        cpu_mem=0,
        start_npu=0,
        pd_type="both",
        fp=16,
        block_size=64,
        req_num=10,
        enable_prefix_caching=False,
        enable_prefix_sharing=False,
        prefix_pool=None,
        prefix_storage=None,
        async_scheduling=True,
    )
    legacy = Scheduler(**common)
    assert legacy._async_adds_a_batch() is False

    mrv2 = Scheduler(**common, model_runner="v2")
    assert mrv2._async_adds_a_batch() is True


def test_webui_default_docker_image_targets_v035():
    from webui.profiler_manager import DEFAULT_VLLM_DOCKER_IMAGE, build_profiler_command

    assert DEFAULT_VLLM_DOCKER_IMAGE == "vllm/vllm-openai:v0.35.0"
    res = build_profiler_command(
        {
            "cmd": "coverage",
            "model": "meta-llama/Llama-3.1-8B",
            "hardware": "H100",
            "exec": {"mode": "docker", "gpu_devices": "0"},
        },
        REPO_ROOT,
    )
    assert res["ok"] is True
    assert "vllm/vllm-openai:v0.35.0" in res["exec_argv"]
