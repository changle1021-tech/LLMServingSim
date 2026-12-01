"""Feature regression tests for DeepSeek-V4.1-Flash and GLM-5.3-Flash.

Covers all simulator capabilities enabled for both architectures:
- DeepSeek-V4.1-Flash: mHC PP handoff, DP=1 compressed KV + MXFP4 weights,
  GroupedKVCacheManager CPU/CXL second-tier prefix pooling & sharing,
  PIM decode attention offload + sub-batch interleaving, MTP speculative
  decoding, Engram EDP > 1 collectives, power + CXL placement, MRV2 native pool.
- GLM-5.3-Flash: synthetic H100 bundle replay, P/D disaggregation (MLA + KDA
  state transfer through Chakra), PIM decode attention offload (preserving NPU
  KDA raw_n_decode) + sub-batch interleaving, MTP drafter passes with
  index_share_for_mtp_iteration and linear_attention_spec, FP8 KV cache,
  CXL/CPU second-tier prefix caching with KDA checkpoints, and PP handoff.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from chakra.src.converter.llm_converter import LLMConverter
from profiler.core.bundle_metadata import read_tp
from profiler.core.moe_deployment import MoeTarget
from serving.core import moe_execution, trace_generator as trace
from serving.core.block_pool import BlockPool, Device
from serving.core.deepseek_v41_geometry import (
    cache_bytes as v41_cache_bytes,
    pim_attention_io_bytes as v41_pim_io,
    pim_effective_kv_len as v41_pim_kv_len,
    pipeline_handoff_bytes as v41_pp_bytes,
    prefix_chunk_bytes as v41_prefix_chunk_bytes,
)
from serving.core.glm5_next_geometry import (
    cache_bytes as glm5_cache_bytes,
    pim_attention_io_bytes as glm5_pim_io,
    pim_effective_kv_len as glm5_pim_kv_len,
    pipeline_handoff_bytes as glm5_pp_bytes,
)
from serving.core.grouped_kv_cache import GroupedKVCacheManager
from serving.core.memory_model import MemoryModel, build_model_prefix_pool, kv_element_bytes
from serving.core.native_memory import native_page_pool
from serving.core.pim_model import PIMModel
from serving.core.power_model import PowerModel
from serving.core.request import Batch, Request
from serving.core.trace_execution import resolve_trace_execution
from serving.core.utils import get_architecture, get_config, get_source_config


REPO_ROOT = Path(__file__).resolve().parents[2]
V41 = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
GLM = "zai-org/GLM-5.3-Flash"
PIM_INI = str(REPO_ROOT / "configs/pim/DDR4_8GB_3200_pim.ini")


@pytest.fixture(autouse=True)
def _repo_perf_root(monkeypatch):
    monkeypatch.setattr(
        trace, "_variant_root",
        lambda hw, model, variant: str(REPO_ROOT / "profiler/perf" / hw / model / variant),
    )
    monkeypatch.setattr(trace, "_perf_db_cache", {})


def _placement(weights="LOCAL", kv_loc="LOCAL", kv_evict="REMOTE:0"):
    return {
        "default": {"weights": weights, "kv_loc": kv_loc, "kv_evict_loc": kv_evict},
        "block": [],
        "layer": {},
    }


def _make_batch(model, *, prefill_qs=(), prefill_ks=(), decode_ks=(),
                pd_kv_send_tokens=0, decode_q_len=1):
    prefill_qs = list(prefill_qs)
    prefill_ks = list(prefill_ks)
    decode_ks = list(decode_ks)
    total_len = sum(prefill_qs) + len(decode_ks) * decode_q_len
    kv_len = sum(prefill_ks) + sum(decode_ks)
    batch = Batch(
        0, model, total_len, kv_len,
        prefill_qs + [decode_q_len] * len(decode_ks),
        prefill_ks + decode_ks,
        len(prefill_qs), len(decode_ks),
        prefill_qs, prefill_ks, decode_ks,
        0, 0,
    )
    batch.pd_kv_send_tokens = pd_kv_send_tokens
    batch.decode_q_len = decode_q_len
    rid = 0
    for q, k in zip(prefill_qs, prefill_ks):
        req = Request(rid, model, q + k, q + k + 4, 0, 0)
        req.num_computed_tokens = k + q
        req.chunk_len = q
        batch.requests.append(req)
        rid += 1
    for k in decode_ks:
        req = Request(rid, model, k, k + 4, 0, 0)
        req.is_init = False
        req.num_computed_tokens = k + decode_q_len
        req.chunk_len = decode_q_len
        batch.requests.append(req)
        rid += 1
    return batch


def _sample_power_model():
    cfg = [{
        "base_node_power": 100,
        "npu": {"H100": {"num_npus": 8, "idle_power": 70, "standby_power": 300, "active_power": 700, "standby_duration": 18}},
        "cpu": {"idle_power": 20, "active_power": 250, "util": 0.15},
        "dram": {"mem_size": 512, "dimm_size": 32, "idle_power": 2.0, "energy_per_bit": 6.0},
        "link": {"num_links": 8, "idle_power": 5, "energy_per_bit": 4.0},
        "nic": {"num_nics": 1, "idle_power": 20},
        "storage": {"num_devices": 2, "idle_power": 5},
    }]
    return PowerModel(cfg)


# ----------------------------------------------------------------------
# DeepSeek-V4.1-Flash tests
# ----------------------------------------------------------------------

def test_v41_execution_contract_and_pp_handoff(tmp_path):
    cfg = get_config(V41)
    contract = resolve_trace_execution(cfg, 2)
    assert contract.activation_bytes == 2
    assert contract.pipeline_transfer_bytes is v41_pp_bytes
    assert contract.drafter is not None
    assert contract.drafter.head_layer == "mtp_shared_head"
    assert contract.unsupported_modes == ()

    # PP=2 trace header carries explicit mHC 4-stream pp_transfer_sizes.
    batch = _make_batch(V41, prefill_qs=[32], prefill_ks=[0])
    out = trace.generate_trace(
        batch, "H100", tp_size=4, pp_size=2, local_ep=4, ep_total=4,
        inputs_root=str(tmp_path), placement=_placement(),
    )
    expected = v41_pp_bytes(cfg, 32)
    assert expected == 32 * ((1 + 4) * cfg["hidden_size"] * 2 + (4 + 16) * 4)
    assert f"pp_transfer_sizes: {expected}" in out.header_line


def test_v41_dp1_memory_kv_and_mxfp4_weights():
    cfg = get_config(V41)
    m = MemoryModel(
        V41, 0, 0, 8, 8, 80, 512, 16, 16,
        enable_prefix_caching=True, enable_prefix_sharing=False,
        prefix_pool=None, prefix_storage=Device.CXL, cxl_mem=1024,
        ep_size=8, pp_size=1, npu_memory_utilization=0.9,
    )
    # MXFP4 experts + FP8 shared fit cleanly on 8x80GB H100 (~40 GB/rank).
    assert 35e9 < m.weight < 46e9
    # Compressed MLA + Indexer global KV (not 40KB/tok GQA).
    tok_bytes, fixed_bytes = v41_cache_bytes(cfg, 16, m.kv_fp)
    assert m.get_kv(16) == tok_bytes
    assert tok_bytes < 60_000
    assert m._state_blocks_per_request() > 0
    assert fixed_bytes > 0
    assert m.storage_pool is not None and m.storage_pool.tier == Device.CXL


def test_v41_grouped_kv_second_tier_cxl_recall_and_sharing():
    source = get_source_config(V41)
    record = read_tp(REPO_ROOT / "profiler/perf/H100" / V41 / "fp8/tp1", "native_memory")
    # Also verify MRV2 is accepted by the native FlashMLA pool.
    scope_v2 = dict(record["scope"], runner="v2")
    layout = native_page_pool(record, source, scope_v2)

    shared_cxl = build_model_prefix_pool(Device.CXL, 1024 * (1024 ** 3), V41, 16, 16)
    assert shared_cxl.block_size == 256
    assert shared_cxl.bytes_per_block == v41_prefix_chunk_bytes(get_config(V41), 256, 2)

    pool0 = BlockPool(Device.NPU, 256, None, layout.page_stride_bytes, enable_caching=True, cache_duplicate_blocks=True)
    pool1 = BlockPool(Device.NPU, 256, None, layout.page_stride_bytes, enable_caching=True, cache_duplicate_blocks=True)
    mgr0 = GroupedKVCacheManager(layout, pool0, lower_pools=[shared_cxl])
    mgr1 = GroupedKVCacheManager(layout, pool1, lower_pools=[shared_cxl])

    tokens = list(range(320))
    req0 = Request(0, V41, 320, 324, 0, 0, tokens)
    assert mgr0.allocate_slots(req0, 320) is not None
    mgr0.cache_blocks(req0, 320)
    _, wt = mgr0.take_traffic()
    assert wt == shared_cxl.bytes_per_block  # 1 complete 256-token coarse chunk written through
    mgr0.free(req0)

    # Instance 1 has an empty NPU pool, so it hits the shared CXL pool for 256 tokens.
    req1 = Request(1, V41, 320, 324, 0, 0, tokens)
    hit, npu_hit, lower_hit = mgr1.get_computed_blocks(req1)
    assert npu_hit == 0 and lower_hit == 256
    assert req1.storage_hit_pool is shared_cxl and req1.storage_hit_blocks == 1
    assert mgr1.allocate_slots(req1, 64, hit, npu_hit, lower_hit) is not None
    recall, _ = mgr1.take_traffic()
    assert recall == shared_cxl.bytes_per_block
    mgr1.cache_blocks(req1, 320)
    mgr1.free(req1)


def test_v41_pim_offload_and_interleaving(tmp_path):
    cfg = get_config(V41)
    pim = PIMModel(0, 512, PIM_INI)
    batch = _make_batch(V41, prefill_qs=[16], prefill_ks=[0], decode_ks=[1024, 2048])
    out = trace.generate_trace(
        batch, "H100", tp_size=8, pp_size=1, local_ep=8, ep_total=8,
        enable_attn_offloading=True, pim_model=pim,
        inputs_root=str(tmp_path), placement=_placement(),
    )
    rows = out.rows
    pim_markers = [r for r in rows if r[0].startswith("PIM ")]
    assert any(r[0] == "PIM 0" for r in pim_markers)
    assert any(r[0] == "PIM END" for r in pim_markers)
    # Decode attention rows run on PIM with indexer_attention name & REMOTE:0.<ch>.
    pim_rows = [r for r in rows if len(r) > 2 and r[0] == "indexer_attention" and r[2].startswith("REMOTE:0.")]
    assert len(pim_rows) > 0
    # Prefill portion still runs on NPU (LOCAL).
    npu_rows = [r for r in rows if len(r) > 2 and r[0] == "indexer_attention" and r[2] == "LOCAL"]
    assert len(npu_rows) == cfg["num_hidden_layers"]
    # Effective KV span differs between SWA layer 0 and compressed layer 2.
    assert v41_pim_kv_len(cfg, 2048, 0) == 128
    assert v41_pim_kv_len(cfg, 2048, 2) == 128 + 512
    assert v41_pim_io(cfg, 8, 2) == ((64 // 8) * 512 * 2, 0, (64 // 8) * 512 * 2)

    # Sub-batch interleaving emits both BATCH_1 and BATCH_2 PIM groups.
    inter_batch = _make_batch(V41, decode_ks=[256, 512])
    inter = trace.generate_trace(
        inter_batch, "H100", tp_size=8, pp_size=1, local_ep=8, ep_total=8,
        enable_attn_offloading=True, enable_sub_batch_interleaving=True, pim_model=pim,
        inputs_root=str(tmp_path), placement=_placement(),
    )
    tags = {r[10] for r in inter.rows if len(r) == 11}
    assert {"BATCH_1", "BATCH_2"}.issubset(tags)


def test_v41_mtp_spec_decode_and_power_with_cxl(tmp_path):
    batch = _make_batch(V41, decode_ks=[128, 256], decode_q_len=4)
    pm = _sample_power_model()
    out = trace.generate_trace(
        batch, "H100", tp_size=8, pp_size=1, local_ep=8, ep_total=8,
        num_speculative_tokens=3, power_model=pm,
        inputs_root=str(tmp_path), placement=_placement(weights="CXL:0", kv_evict="CXL:0"),
    )
    names = [r[0] for r in out.rows]
    assert names.count("mtp_embed") == 3
    assert names.count("mtp_eh_proj") == 3
    assert names.count("mtp_shared_head") == 3
    assert out.rows[-1][0] == "mtp_shared_head"
    assert out.rows[-1][6] == "REMOTE:0"
    assert pm.net_energies[0]["dram"] > 0

    # MemoryModel accounts for MTP drafter weights when num_speculative_tokens > 0.
    m0 = MemoryModel(V41, 0, 0, 8, 8, 80, 512, 16, 16, True, False, None, None, ep_size=8, num_speculative_tokens=0)
    m3 = MemoryModel(V41, 0, 0, 8, 8, 80, 512, 16, 16, True, False, None, None, ep_size=8, num_speculative_tokens=3)
    assert m3.weight > m0.weight


def test_v41_engram_edp_gt1_collectives(tmp_path, monkeypatch):
    monkeypatch.setattr(trace, "_variant_root", lambda hw, model, variant: tmp_path / model)
    monkeypatch.setattr(trace, "_perf_db_cache", {})

    def component_table(root, *, target, expected):
        target = MoeTarget(**target)
        contract = dict(expected, input_dtype="torch.bfloat16", topk_weights_dtype="torch.float32",
                        topk_ids_dtype="torch.int32", gate_weight_bytes=1, expert_weight_bytes=1)
        return SimpleNamespace(target=target, contract=contract, components=target.components,
                               independent_assignments=True, execution_mode=lambda *a: "eager",
                               local_ns=lambda *a: 1, expert_ns=lambda *a: 2)

    monkeypatch.setattr(moe_execution, "component_index", lambda root: {})
    monkeypatch.setattr(moe_execution, "MoeComponentTable", component_table)

    root = tmp_path / V41
    catalog = get_architecture(V41)["catalog"]
    for deg in (1, 2):
        folder = root / f"tp{deg}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "dense.csv").write_text("layer,tokens,time_us\n" + "".join(
            f"{name},{n},5\n" for name in catalog["dense"] for n in (1, 2, 4, 8)))
        (folder / "per_sequence.csv").write_text("layer,sequences,time_us\n" + "".join(
            f"{name},1,1\n" for name in catalog["per_sequence"]))
        (folder / "attention.csv").write_text("layer,prefill_chunk,prefill_key,n_decode,kv_decode,time_us\n" + "".join(
            f"{name},4,1,0,0,1\n" for name in catalog["attention"]))
    (root / "meta.yaml").write_text(yaml.safe_dump({
        "engram_execution": {"per_tp": {"2": dict(tp=2, dp=2, sequence_parallel=True, wkv_tp_size=1, effective_edp_size=2)}}
    }))
    batch = _make_batch(V41, prefill_qs=[4], prefill_ks=[0])
    out = trace.generate_trace(
        batch, "test", tp_size=2, pp_size=1, local_ep=2, ep_total=4,
        dp_rank=0, dp_token_counts=(4, 4), dp_sum_total_len=8, dp_min_total_len=4,
        tp_dim=[True, False], ep_dim=[True, True],
        inputs_root=str(tmp_path), placement=_placement(),
    )
    # Prologue engram_hash and Engram layers emit EDP AllGather over ep_dim (1,1).
    hash_rows = [r for r in out.rows if r[0] == "engram_hash"]
    gate_rows = [r for r in out.rows if r[0] == "engram_gate"]
    assert len(hash_rows) == 1 and hash_rows[0][8] == "ALLGATHER:1,1" and int(hash_rows[0][9]) > 0
    assert len(gate_rows) == 2 and all(r[8] == "ALLGATHER:1,1" and int(r[9]) > 0 for r in gate_rows)


# ----------------------------------------------------------------------
# GLM-5.3-Flash tests
# ----------------------------------------------------------------------

def test_glm53_execution_contract_pp_and_fp8_kv(tmp_path):
    cfg = get_config(GLM)
    contract = resolve_trace_execution(cfg, 2)
    assert contract.unsupported_modes == ()
    assert contract.pipeline_transfer_bytes is glm5_pp_bytes

    # BF16 vs FP8 KV cache sizing
    assert kv_element_bytes(cfg, 2, "auto") == 2
    assert kv_element_bytes(cfg, 2, "fp8") == 1
    bf16_tok, _ = glm5_cache_bytes(cfg, 16, linear=False)
    cfg_fp8 = dict(cfg, kv_cache_dtype="fp8")
    fp8_tok, _ = glm5_cache_bytes(cfg_fp8, 16, linear=False)
    assert bf16_tok - fp8_tok == 16 * cfg["kv_lora_rank"]  # latent halved from 2B to 1B

    # PP=2 trace header carries mHC pp_transfer_sizes.
    batch = _make_batch(GLM, prefill_qs=[32], prefill_ks=[0])
    out = trace.generate_trace(
        batch, "H100", tp_size=4, pp_size=2, local_ep=4, ep_total=4,
        inputs_root=str(tmp_path), placement=_placement(),
    )
    expected = glm5_pp_bytes(cfg, 32)
    assert f"pp_transfer_sizes: {expected}" in out.header_line


def test_glm53_pd_disaggregation_and_chakra_conversion(tmp_path):
    cfg = get_config(GLM)
    batch = _make_batch(GLM, prefill_qs=[64], prefill_ks=[0], pd_kv_send_tokens=64)
    out = trace.generate_trace(
        batch, "H100", tp_size=8, pp_size=1, local_ep=8, ep_total=8,
        pd_type="prefill", inputs_root=str(tmp_path), placement=_placement(),
    )
    mla_sends = [int(r[9]) for r in out.rows if len(r) == 11 and r[0] == "mla_in_proj"]
    kda_sends = [int(r[9]) for r in out.rows if len(r) == 11 and r[0] == "kda_core"]
    assert len(mla_sends) == 11 and all(s > 0 for s in mla_sends)
    assert len(kda_sends) == 34 and all(s > 0 for s in kda_sends)
    exp_mla_tok, exp_mla_fix = glm5_cache_bytes(cfg, 64, tp=8, linear=False)
    _, exp_kda_fix = glm5_cache_bytes(cfg, 0, tp=8, linear=True)
    assert mla_sends[0] == exp_mla_tok + exp_mla_fix
    assert kda_sends[0] == exp_kda_fix

    # Chakra PREFILL converter produces both prefill (0..7) and paired decode-recv (8..15) .et files.
    prefix = str(tmp_path / "glm53_pd")
    LLMConverter(input_filename="", output_filename=prefix, num_npus=8, npu_offset=0).convert_rows(
        out.header_line, trace.indexed_cols(out.rows))
    assert (tmp_path / "glm53_pd.0.et").stat().st_size > 0
    assert (tmp_path / "glm53_pd.8.et").stat().st_size > 0
    # Verify decode receiver .et contains all 45 layer KV/KDA transfer nodes (11 MLA + 34 KDA).
    raw = (tmp_path / "glm53_pd.8.et").read_bytes()
    assert raw.count(b"kv_proj") == 45


def test_glm53_pim_offload_preserves_kda_decode_and_interleaving(tmp_path):
    cfg = get_config(GLM)
    pim = PIMModel(0, 512, PIM_INI)
    batch = _make_batch(GLM, decode_ks=[512, 4096])
    out = trace.generate_trace(
        batch, "H100", tp_size=8, pp_size=1, local_ep=8, ep_total=8,
        enable_attn_offloading=True, pim_model=pim,
        inputs_root=str(tmp_path), placement=_placement(),
    )
    rows = out.rows
    # Only the 11 full_attention layers emit PIM groups with decode attention rows;
    # all 34 KDA layers stay on NPU with positive time.
    assert sum(1 for r in rows if r[0] == "PIM END") == 11
    pim_rows = [r for r in rows if len(r) == 11 and r[0] == "attention" and r[2].startswith("REMOTE:0.")]
    assert len(pim_rows) > 0 and all(int(r[1]) > 0 for r in pim_rows)
    kda_rows = [r for r in rows if len(r) == 11 and r[0] == "kda_core"]
    assert len(kda_rows) == 34 and all(int(r[1]) > 0 for r in kda_rows)
    assert glm5_pim_kv_len(cfg, 4096) == cfg["index_topk"]
    assert glm5_pim_io(cfg, 8, 2) == ((64 // 8) * 256 * 2, 0, (64 // 8) * 256 * 2)

    # Sub-batch interleaving emits both sub-batches cleanly.
    inter_batch = _make_batch(GLM, decode_ks=[256, 512])
    inter = trace.generate_trace(
        inter_batch, "H100", tp_size=8, pp_size=1, local_ep=8, ep_total=8,
        enable_attn_offloading=True, enable_sub_batch_interleaving=True, pim_model=pim,
        inputs_root=str(tmp_path), placement=_placement(),
    )
    tags = {r[10] for r in inter.rows if len(r) == 11}
    assert {"BATCH_1", "BATCH_2"}.issubset(tags)


def test_glm53_mtp_speculative_decoding_and_index_reuse(tmp_path):
    batch = _make_batch(GLM, decode_ks=[256, 512], decode_q_len=4)
    out = trace.generate_trace(
        batch, "H100", tp_size=8, pp_size=1, local_ep=8, ep_total=8,
        num_speculative_tokens=3, inputs_root=str(tmp_path), placement=_placement(),
    )
    names = [r[0] for r in out.rows]
    assert names.count("mtp_embed") == 3
    assert names.count("mtp_eh_proj") == 3
    assert names.count("mtp_head") == 3
    # Target has 11 full-attention layers + pass 0 runs indexer; passes 1 & 2 skip indexer (index_share_for_mtp_iteration=true).
    assert names.count("indexer") == 11 + 1
    assert out.rows[-1][0] == "mtp_head"
    assert out.rows[-1][6] == "REMOTE:0"


def test_glm53_cxl_second_tier_prefix_cache_with_kda_checkpoints():
    shared_cxl = build_model_prefix_pool(Device.CXL, 1024 * (1024 ** 3), GLM, 16, 16)
    m0 = MemoryModel(
        GLM, 0, 0, 8, 8, 80, 512, 16, 16,
        enable_prefix_caching=True, enable_prefix_sharing=True,
        prefix_pool=shared_cxl, prefix_storage=Device.CXL, cxl_mem=1024,
        ep_size=8, pp_size=1, npu_memory_utilization=0.9,
    )
    m1 = MemoryModel(
        GLM, 1, 0, 8, 8, 80, 512, 16, 16,
        enable_prefix_caching=True, enable_prefix_sharing=True,
        prefix_pool=shared_cxl, prefix_storage=Device.CXL, cxl_mem=1024,
        ep_size=8, pp_size=1, npu_memory_utilization=0.9,
    )
    tokens = list(range(300))
    req0 = Request(0, GLM, 300, 304, 0, 0, tokens)
    assert m0.kv.allocate_slots(req0, 256) is not None
    m0.kv.cache_blocks(req0, 256, completed=True)
    m0.kv.free(req0)

    # Instance 1 hits the shared CXL pool for the 256-token chunk + KDA checkpoint.
    req1 = Request(1, GLM, 300, 304, 0, 0, tokens)
    hit, npu_hit, lower_hit = m1.kv.get_computed_blocks(req1)
    assert npu_hit == 0 and lower_hit == 256
    assert m1.kv.allocate_slots(req1, 44, hit, npu_hit, lower_hit) is not None
    recall, _ = m1.kv.take_traffic()
    assert recall > 0
    m1.kv.free(req1)

    # Decoding past a coarse boundary without output_tok_ids must not raise IndexError.
    req2 = Request(2, GLM, 240, 270, 0, 0, list(range(240)))
    assert m0.kv.allocate_slots(req2, 240) is not None
    m0.kv.cache_blocks(req2, 240, completed=True)
    assert m0.kv.allocate_slots(req2, 16) is not None
    m0.kv.cache_blocks(req2, 256, completed=True)
    m0.kv.free(req2)
