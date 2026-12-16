"""Acquire TP1 tables with one native V4.1 representative stack per process."""

import ctypes
import dataclasses
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

from .bundle_metadata import read_bundle, read_tp, update_bundle, write_tp
from .categories import CATEGORY_BY_NAME, _entry_dict
from .config import architecture_hash, load_architecture, variant_root
from .hooks.batch import Shot
from .hooks.capture_scope_contract import contexts_from_architecture
from .hooks.timings import TimingSample
from .measurement import layerwise_identity, measurement_token
from .v41_operators import layer_plan, validate_checkpoint
from .v41_tables import bindings, role_record, table_name, validate_publication
from .writer import persist_meta, sink_for


GROUPS = ("dense", "per_sequence", "attention", "moe")


def validate(args, groups, degrees):
    validate_checkpoint(args.model_config)
    if min(args.measurement_iterations, args.moe_rounds) < 1:
        raise ValueError("Measurement iterations and MoE rounds must be positive")
    if tuple(degrees) != (1,) or args.dp_degrees not in (None, (1,), [1]) or args.ep_degrees not in (None, (1,), [1]):
        raise ValueError("V4.1 standard performance tables currently support TP1/DP1/EP1")
    if any(group not in GROUPS for group in groups):
        raise ValueError(f"V4.1 groups are {', '.join(GROUPS)}")
    if "moe" not in groups and (args.dp_degrees is not None or args.ep_degrees is not None):
        raise ValueError("Explicit DP/EP applies only to the MoE slice")
    if args.only_skew or args.profile_mtp or tuple(args.attention_decode_q_lens) != (1,):
        raise ValueError("V4.1 representative profiling covers target prefill and q=1 decode; "
                         "separate skew calibration and speculative execution are unsupported")
    if args.num_hidden_layers is not None or args.hf_overrides:
        raise ValueError("V4.1 representatives are selected from the source configuration; "
                         "use a model config for a different architecture")
    if args.dtype not in (None, "auto", "bfloat16") or args.kv_cache_dtype not in (None, "auto"):
        raise ValueError("V4.1 acquisition requires BF16 activations and native auto cache dtype")


def _child(arch_path, args, index, groups, cache, stage):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from .hooks.v41_grid import ScheduledCapture, engine_for
    from .engine import resolve_attention_max_kv
    from .moe_profile import acquire_components, resolve_targets
    from .sampling import resolve_sampling
    from .hooks.v41_acquisition import memory_snapshot
    import torch

    arch = load_architecture(arch_path)
    plan = layer_plan(args.model_config["text_config"], index)
    with engine_for(args, plan, components=groups == ("moe",)) as (llm, kwargs, limits):
        scoped = dataclasses.replace(args, attention_max_kv=resolve_attention_max_kv(args, limits))
        capture = ScheduledCapture(llm, plan)
        scopes = contexts_from_architecture(arch)
        facts = dict(block_size=limits.block_size, max_model_len=limits.max_model_len,
                     num_cache_tokens=limits.num_cache_tokens, layers=plan["layers"],
                     attention_backend=type(capture.target.attn).__name__,
                     cache_dtype=str(capture.target.attn.kv_cache_dtype),
                     gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                     engine_kwargs=kwargs, attention_max_kv=scoped.attention_max_kv)
        if groups == ("moe",):
            targets = resolve_targets(arch, dataclasses.replace(args, dp_degrees=(1,), force=False), [1])
            # Keep round checkpoints across a failed process or interrupted publication.
            spool = cache / "components"
            if args.force and spool.exists():
                shutil.rmtree(spool)
            acquire_components(llm, args, targets, spool, limits.max_num_batched_tokens)
            record = read_tp(spool / "tp1", "moe_components")
            for entry in record["entries"]:
                source = spool / "tp1" / entry["path"]
                dest = stage / "tp1" / entry["path"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, dest)
            write_tp(stage / "tp1", "moe_components", record)
            write_tp(stage / "tp1", "v41_moe_stack", dict(facts, memory=memory_snapshot()))
            return
        # One physical activity may only belong to one category. Include the MoE
        # parent when auditing ownership, even though its timings use separate RPCs.
        active_catalog = _entry_dict(arch.catalog.moe, arch)
        role_bindings = {}
        for group in GROUPS:
            if group == "moe":
                continue
            local, shared = bindings(args.model_config, arch, index, group)
            role_bindings[group] = local, shared
            entries = CATEGORY_BY_NAME[group]().catalog_slice(arch)
            active_catalog.update({name: entries[name] for name in (*local, *shared)})
        for group in groups:
            category = CATEGORY_BY_NAME[group]()
            local, shared = role_bindings[group]
            catalog = category.catalog_slice(arch)
            limits.sampling_plan = resolve_sampling(scoped, limits, 1, include_stable=group == "dense",
                                                    meta=read_bundle(stage))
            shots = category.compose_shots(arch, scoped, limits, 1)
            identity = _identity(args, arch_path, catalog, scopes)
            # Keep an interrupted large attention grid resumable, without
            # exposing partial rows to serving or loading all traces into RAM.
            directory = cache / group
            directory.mkdir(parents=True, exist_ok=True)
            database = directory / f"layer-{index}.sqlite"
            with sqlite3.connect(database) as db:
                db.execute("CREATE TABLE IF NOT EXISTS samples (identity TEXT, shot TEXT, times TEXT, "
                           "PRIMARY KEY (identity,shot))")
                db.execute("DROP TABLE IF EXISTS current_grid")
                db.execute("CREATE TABLE current_grid (shot TEXT PRIMARY KEY)")
                signature = _sample_key(identity, facts)
                count = 0
                for shot in shots:
                    key = json.dumps(shot.as_dict(), separators=(",", ":"))
                    db.execute("INSERT OR IGNORE INTO current_grid VALUES (?)", (key,))
                    present = db.execute("SELECT 1 FROM samples WHERE identity=? AND shot=?",
                                         (signature, key)).fetchone()
                    if not present or args.force:
                        times = capture.measure(shot, active_catalog, scopes, local, shared, args.measurement_iterations)
                        if not times or not all(math.isfinite(t) and t > 0 for t in times.values()):
                            raise ValueError(f"Missing positive CUDA time in V4.1 {group} layer {index}: {times}")
                        db.execute("INSERT OR REPLACE INTO samples VALUES (?,?,?)",
                                   (signature, key, json.dumps(times, allow_nan=False)))
                        db.commit()
                    count += 1
                if not count:
                    raise ValueError(f"No feasible {group} shots for V4.1 layer {index}")
            print(f"V4.1 layer {index}, {group}: {count} shots", flush=True)
        # These limits belong to a compact acquisition stack, never to the
        # full model's serving KV inventory.
        facts["memory"] = memory_snapshot()
        for group in groups:
            write_tp(stage / "tp1", f"v41_{group}_stack_{index}", facts)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _sample_key(identity, facts):
    return _digest([identity, {k: v for k, v in facts.items() if k != "memory"}])


def _identity(args, arch_path, catalog, scopes, runtime_versions=None):
    identity = layerwise_identity(catalog, args.measurement_iterations, scope_contexts=scopes,
                                  runtime_versions=runtime_versions)
    identity["method"]["preparation"]["kv"] = "native scheduled prompt prefix before each capture"
    identity["v41"] = dict(schema=1, model=args.model, hardware=args.hardware, variant=args.effective_variant,
                           config_sha256=hashlib.sha256(json.dumps(args.model_config, sort_keys=True).encode()).hexdigest(),
                           architecture_sha256=architecture_hash(arch_path),
                           aggregation="per original role and call site")
    return identity


def _write_category(args, arch_path, group, reps, cache, stage):
    arch = load_architecture(arch_path)
    category = CATEGORY_BY_NAME[group]()
    identity = _identity(args, arch_path, category.catalog_slice(arch), contexts_from_architecture(arch))
    token = measurement_token(identity)
    tp = stage / "tp1"
    sink = sink_for(category, tp, measurement=token)
    lookup = {}
    slots = args.model_config["text_config"]["engram_layer_ids"]
    for index in reps:
        local, shared = bindings(args.model_config, arch, index, group)
        if not local and not shared:
            continue
        expected = set(shared.values()).union(key for keys in local.values() for key in keys)
        path = cache / group / f"layer-{index}.sqlite"
        facts = read_tp(tp, f"v41_{group}_stack_{index}")
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
            rows = db.execute("SELECT g.shot,s.times FROM current_grid g LEFT JOIN samples s "
                              "ON s.shot=g.shot AND s.identity=?", (_sample_key(identity, facts),))
            count = 0
            regimes = set()
            for raw, times in rows:
                values = json.loads(times) if times else {}
                if set(values) != expected or not all(math.isfinite(t) and t > 0 for t in values.values()):
                    raise ValueError(f"Incomplete V4.1 {group} grid at original layer {index}")
                shot = Shot.hydrate(json.loads(raw))
                regimes.add((shot.n_prefill > 0, len(shot.requests) > shot.n_prefill))
                key = table_name("engram_lookup", index)
                if key in values:
                    lookup.setdefault(raw, {})[index] = values.pop(key)
                samples = [TimingSample(name, t) for name, t in values.items()]
                for point in category.extract_points(shot, samples, arch, 1):
                    sink.coalesce(point)
                count += 1
            if not count:
                raise ValueError(f"Empty V4.1 {group} grid at original layer {index}")
            if group == "attention" and regimes != {(True, False), (False, True), (True, True)}:
                raise ValueError("Attention grid needs feasible prefill, decode and mixed shots; increase batch or KV limits")
    for raw, tables in lookup.items():
        if set(tables) != set(slots):
            raise ValueError("The shared Engram lookup needs a measurement from every table")
        for point in category.extract_points(Shot.hydrate(json.loads(raw)),
                                             [TimingSample("engram_lookup", sum(tables.values()))], arch, 1):
            sink.coalesce(point)
    sink.stage_measurement(identity, replace=True)
    sink.flush()


def _exchange(left, right):
    """Atomically exchange two complete same-filesystem bundle directories (Linux)."""
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    if rename(-100, os.fsencode(left), -100, os.fsencode(right), 2):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _collect_stack(arch_path, args, index, selected, cache, stage):
    process = multiprocessing.get_context("spawn").Process(
        target=_child, args=(arch_path, args, index, selected, cache, stage))
    process.start()
    try:
        process.join()
    except BaseException:
        process.terminate()
        process.join()
        raise
    if process.exitcode:
        raise RuntimeError(f"V4.1 original layer {index}, {selected}: acquisition failed ({process.exitcode})")


def _cache_directory(work, args, arch_path):
    from .hooks.v41_acquisition import require_cuda
    torch, vllm = require_cuda()
    options = dataclasses.asdict(args)
    options.pop("force")
    native = {key: value for key, value in os.environ.items()
              if key.startswith(("VLLM_", "FLASHINFER_", "TORCH_CUDA_"))}
    return work / "samples" / _digest([options, architecture_hash(arch_path), native,
                                      torch.cuda.get_device_name(), str(torch.__version__),
                                      str(torch.version.cuda), str(vllm.__version__)])


def _publish(stage, root, work, old):
    metadata = read_bundle(stage)
    complete = metadata["v41_complete"]
    if complete:
        validate_publication(stage, metadata)
    pending = work / "pending"
    destination = pending if old.get("synthetic") is True and not complete else root
    if destination == root and old.get("synthetic") is True:
        # Put a recoverable copy in place before exchanging the public directory.
        # Both trees are on this filesystem; immutable files can share their inodes.
        backup = Path(tempfile.mkdtemp(prefix="synthetic-", dir=work)) / root.name
        shutil.copytree(root, backup, copy_function=os.link)
    if destination.exists():
        _exchange(stage, destination)
    else:
        stage.rename(destination)
    if destination == root and pending.exists():
        shutil.rmtree(pending)
    return destination


def run(args, arch_path, out_root, *, group=None, tp=None):
    groups = GROUPS if group is None else (group,)
    degrees = args.tp_degrees if tp is None else (tp,)
    if tp is not None and tp not in args.tp_degrees:
        raise ValueError("--tp-refresh must be in the selected TP degrees")
    validate(args, groups, degrees)
    root = variant_root(Path(out_root), args)
    work = root.parent / ("." + root.name + "-v41-acquisition")
    cache = _cache_directory(work, args, arch_path)
    cache.mkdir(parents=True, exist_ok=True)
    arch = load_architecture(arch_path)
    roles = role_record(args.model_config)
    reps = list(dict.fromkeys(roles["representatives"]))
    with (work / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = read_bundle(root)
        source = work / "pending" if old.get("synthetic") is True else root
        previous = read_bundle(source)
        if source.exists() and previous.get("v41_roles") != roles:
            raise ValueError(f"Incompatible existing V4.1 output at {source}; select a fresh --out-root")
        with tempfile.TemporaryDirectory(dir=work, prefix="publish-") as temporary:
            stage = Path(temporary) / root.name
            if source.exists():
                shutil.copytree(source, stage)
            else:
                (stage / "tp1").mkdir(parents=True)
            for index in reps:
                selected = tuple(g for g in groups if g != "moe" and any(bindings(args.model_config, arch, index, g)))
                if selected:
                    _collect_stack(arch_path, args, index, selected, cache, stage)
            for g in groups:
                if g != "moe":
                    _write_category(args, arch_path, g, reps, cache, stage)
            if "moe" in groups:
                _collect_stack(arch_path, args, 0, ("moe",), cache, stage)
                from serving.core.moe_components import MoeComponentTable
                from .moe_deployment import MoeTarget
                text = args.model_config["text_config"]
                # Exercise the simulator's native contract and interpolation domain
                # before replacing any usable package with a refreshed MoE table.
                MoeComponentTable(stage / "tp1", target=vars(MoeTarget(1, 1, 1, 0)),
                    expected=dict(model=args.model, hardware=args.hardware, variant=args.effective_variant,
                                  global_experts=text["n_routed_experts"], global_top_k=text["num_experts_per_tok"],
                                  hidden_dim=text["hidden_size"], intermediate_size=text["moe_intermediate_size"]))
            if groups == ("moe",):
                facts = read_tp(stage / "tp1", "v41_moe_stack")
            else:
                group_with_limits = "attention" if "attention" in groups else groups[0]
                facts = read_tp(stage / "tp1", f"v41_{group_with_limits}_stack_0")
            device = facts.get("gpu")
            if (device and previous.get("gpu") not in (None, "unknown", device)
                    and set(previous.get("v41_measured_groups", [])) - set(groups)):
                raise ValueError("V4.1 slices must use the measured device of the existing bundle; "
                                 "choose a different --hardware label or --out-root")
            scoped = dataclasses.replace(args, attention_max_kv=facts["attention_max_kv"])
            persist_meta(scoped, arch_path, facts["engine_kwargs"], stage,
                         records_engine="attention" in groups, records_attention_grid="attention" in groups,
                         records_skew=False, measured_categories=groups)
            def seal(meta):
                meta.update(synthetic=False, v41_roles=roles, tp_degrees=[1])
                if device:
                    meta["gpu"] = device
                acquired = set(meta.get("v41_measured_groups", [])) | set(groups)
                meta["v41_measured_groups"] = sorted(acquired)
                meta["v41_complete"] = acquired == set(GROUPS)
                meta["v41_skew_calibration"] = "unavailable"
            update_bundle(stage, seal)
            destination = _publish(stage, root, work, old)
    print(f"V4.1 {', '.join(groups)} saved at {destination}", flush=True)
