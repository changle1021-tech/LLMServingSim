"""CLI metadata extraction and repository catalog discovery for WebUI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from serving.cli_args import build_arg_parser

# Groupings for CLI flags in the UI. Flags not listed here fall into "other"
# automatically so newly added argparse flags appear without touching webui.
_CLI_GROUP_MAP: dict[str, str] = {
    # Scheduling
    "max_num_seqs": "scheduling",
    "max_num_batched_tokens": "scheduling",
    "long_prefill_token_threshold": "scheduling",
    "async_scheduling": "scheduling",
    "reserve_full_isl": "scheduling",
    "skip_prefill": "scheduling",
    # Cache & Memory
    "enable_prefix_caching": "memory",
    "enable_chunked_prefill": "memory",
    "enable_prefix_sharing": "memory",
    "prefix_storage": "memory",
    "npu_memory_utilization": "memory",
    "block_size": "memory",
    "enable_local_offloading": "memory",
    # Speculative Decoding
    "num_speculative_tokens": "spec_decode",
    "spec_acceptance_rate": "spec_decode",
    "spec_position_acceptance": "spec_decode",
    "spec_acceptance_policy": "spec_decode",
    # Routing & MoE
    "request_routing_policy": "routing",
    "expert_routing_policy": "routing",
    "gate_stats": "routing",
    "enable_block_copy": "routing",
    # PIM
    "enable_attn_offloading": "pim",
    "enable_sub_batch_interleaving": "pim",
    # Output & Debug
    "output": "output",
    "run_id": "output",
    "inputs_root": "output",
    "log_level": "output",
    "log_interval": "output",
    "save_trace_text": "output",
    "keep_inputs": "output",
    # Managed by dedicated tabs (still exposed in metadata with group="managed")
    "cluster_config": "managed",
    "dataset": "managed",
    "num_reqs": "managed",
    "network_backend": "managed",
    "ns3_fault_config": "managed",
    "validate_only": "managed",
}

_GROUP_LABELS: list[dict[str, str]] = [
    {"id": "scheduling", "label": "Scheduling"},
    {"id": "memory", "label": "Cache & Memory"},
    {"id": "spec_decode", "label": "Speculative Decoding"},
    {"id": "routing", "label": "Routing & MoE"},
    {"id": "pim", "label": "PIM Offloading"},
    {"id": "output", "label": "Output & Logging"},
    {"id": "other", "label": "Other Flags"},
]


def _action_kind(action: argparse.Action) -> str:
    cls_name = type(action).__name__
    if "BooleanOptionalAction" in cls_name:
        return "bool_optional"
    if isinstance(action, argparse._StoreTrueAction):
        return "store_true"
    if isinstance(action, argparse._StoreFalseAction):
        return "store_false"
    if action.choices is not None:
        return "choice"
    if action.type is int:
        return "int"
    if action.type is float:
        return "float"
    return "str"


def export_cli_metadata() -> dict[str, Any]:
    """Introspect ``serving.cli_args.build_arg_parser()`` into JSON metadata."""
    parser = build_arg_parser()
    flags: list[dict[str, Any]] = []
    for action in parser._actions:
        if isinstance(action, argparse._HelpAction):
            continue
        if not action.option_strings:
            continue
        primary_flag = next(
            (opt for opt in action.option_strings if opt.startswith("--") and not opt.startswith("--no-")),
            action.option_strings[0],
        )
        kind = _action_kind(action)
        flags.append({
            "dest": action.dest,
            "flag": primary_flag,
            "option_strings": list(action.option_strings),
            "kind": kind,
            "default": action.default,
            "choices": list(action.choices) if action.choices is not None else None,
            "help": action.help or "",
            "group": _CLI_GROUP_MAP.get(action.dest, "other"),
        })
    return {
        "groups": _GROUP_LABELS,
        "flags": flags,
    }


def list_models(repo_root: Path) -> list[dict[str, Any]]:
    """Scan ``configs/model/**.json`` for available models."""
    models_dir = repo_root / "configs" / "model"
    results: list[dict[str, Any]] = []
    if not models_dir.is_dir():
        return results
    for path in sorted(models_dir.rglob("*.json")):
        rel = path.relative_to(models_dir)
        model_id = str(rel.with_suffix("")).replace("\\", "/")
        info: dict[str, Any] = {
            "id": model_id,
            "path": str(path.relative_to(repo_root)).replace("\\", "/"),
            "num_hidden_layers": None,
            "model_type": None,
            "is_moe": False,
        }
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            text_cfg = data.get("text_config", data) if isinstance(data, dict) else {}
            if isinstance(text_cfg, dict):
                info["num_hidden_layers"] = text_cfg.get("num_hidden_layers")
                info["model_type"] = text_cfg.get("model_type") or data.get("model_type")
                experts = (
                    text_cfg.get("num_local_experts")
                    or text_cfg.get("num_experts")
                    or text_cfg.get("n_routed_experts")
                    or 0
                )
                info["is_moe"] = bool(experts and experts > 0)
        except Exception:
            pass
        results.append(info)
    return results


def _extract_npu_mem_defaults(loaded: dict[str, Any]) -> dict[str, float | int]:
    """Extract numeric ``npu_mem`` defaults (mem_size, mem_bw, mem_latency) from hardware.yaml."""
    out: dict[str, float | int] = {}
    raw_defaults = loaded.get("defaults")
    raw_npu = raw_defaults.get("npu_mem") if isinstance(raw_defaults, dict) else None
    if isinstance(raw_npu, dict):
        for key in ("mem_size", "mem_bw", "mem_latency"):
            entry = raw_npu.get(key)
            val = entry.get("value") if isinstance(entry, dict) else entry
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                out[key] = val
    spec = loaded.get("spec")
    if isinstance(spec, dict):
        if "mem_size" not in out and isinstance(spec.get("memory_total_gib"), (int, float)):
            out["mem_size"] = spec["memory_total_gib"]
        if "mem_bw" not in out and isinstance(spec.get("memory_bw_gbps"), (int, float)):
            out["mem_bw"] = spec["memory_bw_gbps"]
    out.setdefault("mem_latency", 0)
    return out


def list_hardware(repo_root: Path) -> list[dict[str, Any]]:
    """Scan ``profiler/perf/<hw>/`` for profiled hardware and available models."""
    perf_dir = repo_root / "profiler" / "perf"
    results: list[dict[str, Any]] = []
    if not perf_dir.is_dir():
        return results
    for hw_dir in sorted(p for p in perf_dir.iterdir() if p.is_dir()):
        profiled_models: list[str] = []
        for sub in sorted(hw_dir.iterdir()):
            if not sub.is_dir():
                continue
            # Perf layout is profiler/perf/<hw>/<org>/<model>/<variant>/...
            nested = [
                child for child in sorted(sub.iterdir())
                if child.is_dir() and any(
                    (g.is_dir() and ((g / "meta.yaml").is_file() or any(g.glob("tp*"))))
                    for g in child.iterdir()
                )
            ]
            if nested:
                for child in nested:
                    profiled_models.append(f"{sub.name}/{child.name}")
            else:
                profiled_models.append(sub.name)
        defaults: dict[str, Any] = {}
        npu_mem: dict[str, float | int] = {}
        try:
            from serving.core.hardware_defaults import load_hardware_yaml
            loaded = load_hardware_yaml(hw_dir.name)
            if isinstance(loaded, dict):
                defaults = loaded
                npu_mem = _extract_npu_mem_defaults(loaded)
        except Exception:
            pass
        results.append({
            "name": hw_dir.name,
            "profiled_models": profiled_models,
            "defaults": defaults,
            "npu_mem": npu_mem,
        })
    return results


# Curated representative cluster templates shown in the WebUI template selector.
# Other configs in configs/cluster/ remain untouched on disk and can still be
# imported via the JSON import button.
CURATED_CLUSTER_TEMPLATES: list[tuple[str, str]] = [
    ("single_node_single_instance.json", "单节点单卡（基础样例）"),
    ("single_node_tp_pp_instance.json", "单节点 TP+PP 并行"),
    ("single_node_moe_dp_ep_instance.json", "单节点 MoE DP+EP"),
    ("single_node_pd_instance.json", "单节点 PD 分离"),
    ("dual_node_moe_dp_ep_intra_inter_instance.json", "双节点 MoE 跨节点 DP+EP"),
    ("four_node_moe_tp2dp4ep8_tiered.json", "四节点 MoE 分层拓扑 [ns-3]"),
    ("four_node_moe_tp2dp4ep8_clos.json", "四节点 MoE Clos 拓扑 [ns-3]"),
    ("h100_deepseek_v41_dp16_ep16.json", "H100 双节点 DeepSeek-V4.1-Flash 混部 DP16+EP16 [ns-3]"),
    ("h100_deepseek_v41_pd_16p16d_tp8pp2ep8.json", "H100 四节点 DeepSeek-V4.1-Flash PD 分离 16P+16D [ns-3]"),
]


def list_clusters(repo_root: Path) -> list[dict[str, Any]]:
    """Return curated representative templates from ``configs/cluster/``."""
    cluster_dir = repo_root / "configs" / "cluster"
    results: list[dict[str, Any]] = []
    if not cluster_dir.is_dir():
        return results
    for filename, label in CURATED_CLUSTER_TEMPLATES:
        path = cluster_dir / filename
        if not path.is_file():
            continue
        entry: dict[str, Any] = {
            "name": path.name,
            "label": label,
            "path": f"configs/cluster/{path.name}",
            "num_nodes": None,
            "has_ns3": False,
            "models": [],
        }
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                entry["num_nodes"] = data.get("num_nodes", len(data.get("nodes", [])))
                entry["has_ns3"] = isinstance(data.get("ns3"), dict)
                models: set[str] = set()
                for node in data.get("nodes", []):
                    for inst in node.get("instances", []):
                        m = inst.get("model_name")
                        if m:
                            models.add(m)
                entry["models"] = sorted(models)
        except Exception:
            pass
        results.append(entry)
    return results


def list_workloads(repo_root: Path) -> list[dict[str, Any]]:
    """Scan ``workloads/*.jsonl`` with lightweight summary stats."""
    wl_dir = repo_root / "workloads"
    results: list[dict[str, Any]] = []
    if not wl_dir.is_dir():
        return results
    for path in sorted(wl_dir.glob("*.jsonl")):
        stat = path.stat()
        count = 0
        is_agentic = False
        try:
            with path.open("r", encoding="utf-8") as fh:
                for idx, line in enumerate(fh):
                    line = line.strip()
                    if not line:
                        continue
                    count += 1
                    if idx == 0:
                        first = json.loads(line)
                        if isinstance(first, dict) and "sub_requests" in first:
                            is_agentic = True
        except Exception:
            pass
        results.append({
            "name": path.name,
            "path": f"workloads/{path.name}",
            "size_bytes": stat.st_size,
            "num_entries": count,
            "is_agentic": is_agentic,
        })
    return results
