"""Single-device acquisition plans for DeepSeek-V4.1 Flash backbone operators."""

import copy
import hashlib
import json
import multiprocessing
import os
import tempfile
from pathlib import Path

from .moe_deployment import MoeTarget
from .moe_geometry import ExpertPlacement


def add_parser(sub):
    parser = sub.add_parser("v41-operators", help="Measure a V4.1 representative stack or one EP rank on one CUDA device.")
    parser.add_argument("model", help="Local config JSON or catalog model ID.")
    parser.add_argument("--part", choices=("layers", "experts"), default="layers")
    parser.add_argument("--layer", type=int, help="Original backbone index. Default: each distinct attention role.")
    parser.add_argument("--tokens", type=int, default=128,
                        help="Single-request prompt length, or gathered token rows for the expert kernel.")
    parser.add_argument("--history", type=int, default=0, help="Native prefill tokens to run before the timed prompt chunk.")
    parser.add_argument("--tp", type=int, default=1, help="Expert deployment TP degree.")
    parser.add_argument("--dp", type=int, help="Expert deployment DP degree. Defaults to 1, or EP/TP if EP is given.")
    parser.add_argument("--ep", type=int, help="Expert deployment EP degree, equal to TP times DP.")
    parser.add_argument("--sequence-parallel", action="store_true", help="Use the target TP/DP sequence-parallel expert configuration.")
    parser.add_argument("--ep-rank", type=int, default=0)
    parser.add_argument("--active-experts", type=int, help="Distinct active local experts for the routed stimulus.")
    parser.add_argument("--local-assignments", type=int, help="Total local token/expert pairs for the stimulus.")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--kv-cache-mib", type=int, default=1024, help="Explicit KV pool budget for a representative stack.")
    parser.add_argument("--tokenizer", help="Original model tokenizer ID or local directory for Engram.")
    parser.add_argument("--plan", action="store_true", help="Print allocation geometry without importing vLLM or torch.")
    parser.add_argument("--out", type=Path, default=Path("v41-measurements"))
    parser.set_defaults(log_level="INFO")


def _owners(text, layer):
    if not text["compress_ratios"][layer]:
        return None, None
    return tuple(max(i for i in text[key] if i <= layer)
                 for key in ("kv_source_layer_ids", "index_source_layer_ids"))


def layer_plan(text, layer):
    count = text["num_hidden_layers"]
    if not 0 <= layer < count:
        raise ValueError(f"Original backbone index must be in [0, {count})")
    kv, index = _owners(text, layer)
    candidate = text["candidate_source_layer_id"]
    # A prior index producer can itself consume the candidate writer's output.
    # Walk transitive dependencies; layer 0 establishes the shifted mHC input.
    needed = {0}
    pending = [layer]
    visited = set()
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        needed.add(current)
        for producer in _owners(text, current):
            if producer is not None and producer < current:
                pending.append(producer)
        if current in text["index_source_layer_ids"] and 0 <= candidate < current:
            pending.append(candidate)
    role = dict(first=layer == 0, compression=text["compress_ratios"][layer],
                kv_source=kv == layer, index_source=index == layer,
                index_reuses_kv=index is not None and index != kv,
                candidate=("none" if index is None or candidate < 0 or index < candidate else
                           "write" if index == layer == candidate else
                           "reuse-writer" if index == candidate else "index-after-writer"),
                engram_slot=(text["engram_layer_ids"].index(layer)
                             if layer in text["engram_layer_ids"] else None))
    return dict(layer=layer, layers=sorted(needed), role=role, kv_owner=kv, index_owner=index)


def compact_config(config, plan):
    """Keep native layer-to-cache references and both original Engram table slots."""
    result = copy.deepcopy(config)
    text = result["text_config"]
    layers = plan["layers"]
    mapping = {old: new for new, old in enumerate(layers)}
    count = len(layers)
    text["num_hidden_layers"] = count
    text["compress_ratios"] = [text["compress_ratios"][i] for i in layers]
    for field in ("kv_source_layer_ids", "index_source_layer_ids"):
        text[field] = [mapping[i] for i in text[field] if i in mapping]
    text["candidate_source_layer_id"] = mapping.get(text["candidate_source_layer_id"], -1)
    engram = text["engram_layer_ids"]
    if any(i in mapping for i in engram):
        # Inactive slots keep their bucket primes and offsets, without a table
        # allocation. The hash constructor uses original IDs for its RNG seeds.
        text["engram_layer_ids"] = [mapping.get(i, count + slot) for slot, i in enumerate(engram)]
    else:
        text["engram_layer_ids"], text["engram_num_embeddings"] = [], []
    text["num_nextn_predict_layers"] = 0
    text["dspark_target_layer_ids"] = []
    return result


def validate_checkpoint(config):
    quant = config.get("quantization_config", {})
    if (config.get("model_type") != "deepseek_v41" or quant.get("expert_dtype") != "fp4"
            or quant.get("quant_method") not in ("fp8", "deepseek_v4_fp8")
            or quant.get("weight_block_size") != [32, 32] or quant.get("scale_fmt") != "ue8m0"
            or quant.get("activation_scheme") != "dynamic" or quant.get("moe_quant_algo")
            or config.get("dtype") != "bfloat16"):
        raise ValueError("Expected the BF16 activation, block FP8 / MXFP4 DeepSeek-V4.1 config")


def representative_layers(text):
    """Original layer to first equivalent backbone role, for collection and lookup."""
    first = {}
    result = []
    for index in range(text["num_hidden_layers"]):
        role = tuple(layer_plan(text, index)["role"].items())
        result.append(first.setdefault(role, index))
    return result


def make_plans(config, args):
    validate_checkpoint(config)
    text = config["text_config"]
    if min(args.tokens, args.iterations, args.kv_cache_mib) < 1:
        raise ValueError("Tokens, iterations and KV cache budget must be positive")
    if args.history < 0 or (args.history and args.part != "layers"):
        raise ValueError("--history requires a nonnegative layer history")
    if args.part == "layers":
        if (args.tp != 1 or args.dp not in (None, 1) or args.ep not in (None, 1)
                or args.ep_rank or args.sequence_parallel or args.active_experts is not None
                or args.local_assignments is not None):
            raise ValueError("Layer measurements use native TP1. Expert placement options require --part experts")
        if args.history + args.tokens + 2 > text["max_position_embeddings"]:
            raise ValueError("Prompt plus two output tokens exceeds the model context")
        indices = range(text["num_hidden_layers"]) if args.layer is None else [args.layer]
        roles, plans = set(), []
        for layer in indices:
            plan = layer_plan(text, layer)
            role = tuple(plan["role"].values())
            if role in roles:
                continue
            roles.add(role)
            elements = 3 * text["hidden_size"] * text["moe_intermediate_size"] * text["n_routed_experts"]
            plan["routed_checkpoint_bytes"] = len(plan["layers"]) * (elements // 2 + elements // 32)
            slots = [i for i, layer_id in enumerate(text["engram_layer_ids"]) if layer_id in plan["layers"]]
            dim = text["engram_head_dim"]
            plan["engram_host_table_bytes_upper_bound"] = sum(
                text["engram_num_embeddings"][i] * (dim + dim // 32) for i in slots)
            plans.append(plan)
        return plans

    if args.layer is not None:
        raise ValueError("--layer applies to the representative stack")
    if args.tp < 1 or (args.ep is not None and (args.ep < 1 or args.ep % args.tp)):
        raise ValueError("EP must be a positive multiple of a positive TP")
    dp = args.dp if args.dp is not None else (args.ep // args.tp if args.ep else 1)
    target = MoeTarget(args.tp, dp, args.ep if args.ep is not None else args.tp * dp, args.ep_rank,
                       args.sequence_parallel)
    placement = ExpertPlacement(text["n_routed_experts"], text["num_experts_per_tok"], target.ep, target.rank)
    local = len(placement.local_global_ids)
    pairs = args.tokens * placement.global_top_k
    assignments = args.local_assignments
    if assignments is None:
        assignments = min(pairs, max(1, (pairs * local + placement.global_experts // 2) // placement.global_experts))
        if args.active_experts is not None:
            low, high = placement.assignment_bounds(args.tokens, args.active_experts)
            assignments = min(high, max(low, assignments))
    active = min(local, assignments) if args.active_experts is None else args.active_experts
    low, high = placement.assignment_bounds(args.tokens, active)
    if not low <= assignments <= high:
        raise ValueError(f"Local assignments must be in [{low}, {high}] for the requested active experts")
    elements = 3 * text["hidden_size"] * text["moe_intermediate_size"] * local
    return [dict(target=vars(target), local_ids=list(placement.local_global_ids),
                 global_experts=placement.global_experts, top_k=placement.global_top_k,
                 active_experts=active, assignments=assignments,
                 packed_weight_bytes=elements // 2, scale_bytes=elements // 32)]


def _acquire(args, config, model, plan, dest):
    from .hooks.v41_acquisition import measure_experts, measure_layer, memory_snapshot, require_cuda

    if args.part == "layers":
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    torch, vllm = require_cuda()
    torch.cuda.reset_peak_memory_stats()
    if args.part == "experts":
        from vllm.config import VllmConfig, set_current_vllm_config
        with set_current_vllm_config(VllmConfig()):
            measurement = measure_experts(args, config, plan)
    else:
        measurement = measure_layer(args, config, model, plan)
    record = dict(model=model, config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                  device=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                  vllm_version=vllm.__version__, tokens=args.tokens, plan=plan,
                  memory=memory_snapshot(), measurement=measurement)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=dest.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(record, stream, indent=2, allow_nan=False)
            stream.flush()
            os.link(tmp, dest)
        finally:
            tmp.unlink()
    print(dest, flush=True)


def run(args, config, model):
    plans = make_plans(config, args)
    if args.plan:
        print(json.dumps(plans, indent=2))
        return 0
    # Each representative owns a process, including teardown of pinned tables,
    # the CUDA allocator and vLLM's global attention/workspace registrations.
    for plan in plans:
        key = (f"layer-{plan['layer']}-h{args.history}" if args.part == "layers" else
               f"experts-tp{args.tp}-dp{plan['target']['dp']}-rank{args.ep_rank}-a{plan['active_experts']}-m{plan['assignments']}")
        if args.sequence_parallel:
            key += "-sp"
        dest = args.out / f"{key}-n{args.tokens}.json"
        if dest.exists():
            raise FileExistsError(f"Measurement already exists: {dest}")
        process = multiprocessing.get_context("spawn").Process(
            target=_acquire, args=(args, config, model, plan, dest))
        process.start()
        process.join()
        if process.exitcode:
            raise RuntimeError(f"Single-GPU acquisition failed for {key} (exit {process.exitcode})")
    return 0
