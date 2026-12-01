"""TP1 DeepSeek V4.1 table coordinates shared by acquisition and trace replay."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from .stack import resolve_stack, text_config
from .v41_operators import representative_layers


def role_record(config):
    text = config.get("text_config", config)
    backbone = dict(text_config(config))
    for field in ("transformers_version", "_name_or_path", "vision_config"):
        backbone.pop(field, None)
    geometry = json.dumps(backbone, sort_keys=True, separators=(",", ":")).encode()
    return dict(schema=1, config_sha256=hashlib.sha256(geometry).hexdigest(),
                representatives=representative_layers(text))


def validate_publication(root, meta):
    from .attention_lookup import checksum
    from .moe_deployment import MoeTarget
    tp = Path(root) / "tp1"
    record = meta["per_tp"].get("1") or meta["per_tp"].get(1, {})
    for group in ("dense", "per_sequence", "attention"):
        published = record.get("measurements", {}).get(group, {}).get("publication", {})
        table = tp / f"{group}.csv"
        if (published.get("state") != "complete" or not table.is_file()
                or published.get("csv_sha256") != checksum(table)):
            raise ValueError(f"Incomplete or changed V4.1 {group} table at {tp}")
    entries = record.get("moe_components", {}).get("entries", [])
    if len(entries) != 1 or entries[0]["target"] != vars(MoeTarget(1, 1, 1, 0, False)):
        raise ValueError("Missing native V4.1 TP1/DP1/EP1 component measurements")
    entry = entries[0]
    table = (tp / entry["path"]).resolve()
    if (not table.is_relative_to(tp.resolve()) or entry["coverage"].get("complete") is not True
            or not table.is_file() or entry["coverage"].get("table_sha256") != checksum(table)):
        raise ValueError("Incomplete or changed V4.1 MoE component table")


def table_name(name, representative, site=None):
    suffix = f".{site}" if name == "mhc_shifted_post_pre" else ""
    return f"{name}@{representative}{suffix}"


def bindings(config, arch, representative, category):
    """Match one original trace invocation to one captured module/callable or kernel."""
    spec = resolve_stack(config)[representative]
    block = arch.blocks.attn[spec.attn_block or spec.attn]
    entries = getattr(arch.catalog, category)
    local = defaultdict(list)
    for site in ("pre_attn", "post_attn"):
        for name in getattr(block, site):
            if name in entries:
                local[name].append(table_name(name, representative, site))
    shared = {}
    slots = config["text_config"]["engram_layer_ids"]
    for name in arch.shared.all_layers():
        if name not in entries:
            continue
        if name == "engram_lookup" and representative in slots:
            shared[name] = table_name(name, representative)
        elif name == "engram_hash" and slots and representative == slots[0]:
            shared[name] = name
        elif name not in ("engram_hash", "engram_lookup") and representative == 0:
            shared[name] = name
    return dict(local), shared


def captured_times(result, decoder_ids, target, local, shared):
    """Use the collector's per-call CUDA unions and its uniquely owned raw kernels."""
    metadata = {c["id"]: c for c in result["metadata"]["calls"]}
    owners = {}
    def owner(index):
        if index is None:
            return None
        if index not in owners:
            call = metadata[index]
            module = call["module_id"]
            owners[index] = decoder_ids[module] if module in decoder_ids else owner(call["parent"])
        return owners[index]

    values = defaultdict(list)
    matched_calls = set()
    for call in sorted(result["per_call"], key=lambda c: c["id"]):
        name = call["canonical"]
        if not name:
            continue
        layer = owner(call["id"])
        if (layer == target and name in local) or (layer is None and name in shared):
            values[name].append(call["union_us"])
            matched_calls.add(call["id"])
    for event in result["activity_ledger"]:
        claims = event["claims"]
        layer = owner(event["call"])
        if not claims or layer not in (None, target):
            continue
        if len(claims) != 1:
            raise ValueError(f"Overlapping CUDA owners at V4.1 layer {layer}: {claims}")
        name = claims[0]["canonical"]
        if not ((layer == target and name in local) or (layer is None and name in shared)):
            continue
        index = event["call"]
        while index is not None and index not in matched_calls:
            index = metadata[index]["parent"]
        if index is None:
            values[name].append(event["duration_ns"] / 1000)
    times = {}
    for name, keys in local.items():
        calls = values[name]
        if len(calls) != len(keys):
            raise ValueError(f"V4.1 layer {target} expected {len(keys)} {name} invocation(s), saw {len(calls)}")
        times.update(zip(keys, calls))
    for name, key in shared.items():
        calls = values[name]
        if not calls:
            raise ValueError(f"Missing shared V4.1 CUDA operation {name} in layer {target} acquisition")
        if name != "engram_lookup" and len(calls) != 1:
            raise ValueError(f"Expected one shared V4.1 {name} invocation, saw {len(calls)}")
        times[key] = sum(calls)
    return times
