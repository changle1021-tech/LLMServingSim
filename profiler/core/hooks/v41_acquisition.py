"""Eager single-GPU probes using the V4.1 native attention and MXFP4 paths."""

import json
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch


def require_cuda():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("V4.1 acquisition requires CUDA-enabled PyTorch") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("V4.1 acquisition requires a visible CUDA device")
    import vllm
    return torch, vllm


def memory_snapshot():
    import torch
    free, total = torch.cuda.mem_get_info()
    return dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                device_used_bytes_at_snapshot=total - free, device_total_bytes=total)


def _fill_experts(layer):
    from .dummy_weights import fill_pair
    for name in ("w13", "w2"):
        fill_pair(getattr(layer, name + "_weight"), getattr(layer, name + "_weight_scale"),
                  deadline=float("inf"))


@contextmanager
def _native_dummy_load(original_ids, compact_ids):
    """Prepare packed checkpoints before vLLM's native post-load conversion."""
    import torch
    from vllm.model_executor.model_loader import dummy_loader
    from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
    from vllm.model_executor.layers.quantization.modelopt import KMxfp8Static, ModelOptLinearMethod
    from vllm.models.deepseek_v41.common import engram

    from .dummy_weights import POLICY
    native_load = DummyModelLoader.load_weights
    if getattr(native_load, "_profiler_dummy_policy", None) == POLICY:
        native_load = native_load.__wrapped__
    native_multipliers = engram.compute_hash_multipliers

    initialize = dummy_loader.initialize_single_dummy_weight

    def initialize_tensor(tensor, *args, **kwargs):
        if tensor.device.type != "cpu" or not hasattr(tensor, "engram_vocab_start"):
            return initialize(tensor, *args, **kwargs)
        if tensor.dtype == torch.uint8:
            tensor.fill_(127)  # UE8M0 scale 1.
        elif tensor.dtype == torch.float8_e4m3fn:
            # Native FP8 initialization allocates an FP16 copy of its input.
            # Bound that temporary for a host table with billions of elements.
            for i, chunk in enumerate(tensor.view(-1).split(4 * 1024**2)):
                initialize(chunk, seed=1234 + i)
        else:
            raise ValueError("Unexpected offloaded Engram parameter dtype")

    def load(loader, model, model_config):
        with torch.no_grad(), patch.object(dummy_loader, "initialize_single_dummy_weight", initialize_tensor):
            native_load(loader, model, model_config)
        count = 0
        with torch.no_grad():
            for module in model.modules():
                method = getattr(module, "quant_method", None)
                if isinstance(method, ModelOptLinearMethod) and isinstance(method.wkey, KMxfp8Static):
                    if module.weight_scale.dtype != torch.uint8:
                        raise ValueError("Unexpected native MXFP8 checkpoint scale storage")
                    module.weight_scale.fill_(127)
                if isinstance(method, Mxfp4MoEMethod):
                    _fill_experts(module)
                    count += 1
                for name, param in module.named_parameters(recurse=False):
                    if name == "weight_scale_inv" and param.dtype == torch.float8_e8m0fnu:
                        param.view(torch.uint8).fill_(127)
        if not count:
            raise ValueError("No native MXFP4 expert bank found during dummy initialization")

    def multipliers(layer_ids, max_ngram_size, compressed_vocab_size):
        if tuple(layer_ids) != tuple(compact_ids):
            raise ValueError("Engram slot order changed during native model construction")
        return native_multipliers(tuple(original_ids), max_ngram_size, compressed_vocab_size)

    with patch.object(DummyModelLoader, "load_weights", load), patch.object(
            engram, "compute_hash_multipliers", multipliers):
        yield


def _layer_rows(result, layers, target, catalog):
    """Keep individual calls, their scope and any uncataloged CUDA leaves."""
    from .timings import _match_slice

    metadata = {c["id"]: c for c in result["metadata"]["calls"]}
    calls = {c["id"]: c for c in result["per_call"]}
    owners = {}
    def owner(index):
        if index is None:
            return None
        if index not in owners:
            info = metadata[index]
            module = info["module_id"]
            owners[index] = layers[module] if module in layers else owner(calls[index]["parent"])
        return owners[index]

    rows = []
    for call in calls.values():
        layer = owner(call["id"])
        if layer is not None and layer != target:
            continue
        kind = call["scope_kind"]
        name = _match_slice(call["class_name"], call["ancestors"], catalog[kind]) if kind in catalog else None
        if name and call["union_us"] > 0:
            rows.append(dict(operator=name, layer=layer, scope=kind, time_us=call["union_us"],
                             ancestors=call["ancestors"], kernels=call["descendant_counts"]))
    kernels = []
    for event in result["activity_ledger"]:
        layer = owner(event["call"])
        if event["call"] is None or (layer is not None and layer != target):
            continue
        name, _, start, end, device, stream = event["identity"]
        canonical = _match_slice(name.split("(", 1)[0], event["ancestors"], catalog["module"])
        kernels.append(dict(name=name, layer=layer, canonical=canonical, ancestors=event["ancestors"],
                            time_us=event["duration_ns"] / 1000, start_ns=start, end_ns=end,
                            device=device, stream=stream))
    if not any(row["layer"] == target for row in rows):
        raise ValueError("No target-layer CUDA operator was observed")
    return dict(calls=rows, kernels=kernels)


def measure_layer(args, config, model, plan):
    import torch
    from vllm import LLM, SamplingParams
    from .activity_collector import collect, roots_from_runner
    from .capture_scope_contract import contexts_from_architecture
    from .sampler_shim import wrap_sampler_for_profiling
    from ..config import apply_extensible_kv_cache_policy, load_architecture
    from ..v41_operators import compact_config

    arch = load_architecture(Path(__file__).resolve().parents[2] / "models/deepseek_v41.yaml")
    contexts = contexts_from_architecture(arch)
    catalog = {"module": {}, "operator": {}, "callable": {}}
    for group, name, entry in arch.catalog.all_entries():
        if group == "moe":
            continue
        kind, selector = ("callable", entry.callable.name) if entry.callable else (
            ("operator", entry.operator) if entry.operator else ("module", entry.vllm))
        catalog[kind][name] = dict(vllm=selector, within=entry.within, not_within=entry.not_within)
    from ..categories import _entry_dict
    capture_catalog = {}
    for group in ("dense", "attention", "per_sequence"):
        capture_catalog.update(_entry_dict(getattr(arch.catalog, group), arch))
    compact = compact_config(config, plan)
    text = compact["text_config"]
    n = args.tokens
    total = args.history + n
    budget = max(16, n, min(args.history, 2048))
    llm_kwargs = dict(
        tokenizer=args.tokenizer or model, load_format="dummy",
        skip_tokenizer_init=True, enforce_eager=True, tensor_parallel_size=1,
        distributed_executor_backend="uni", enable_prefix_caching=False,
        async_scheduling=False, language_model_only=True, generation_config="vllm",
        enable_chunked_prefill=True, max_num_seqs=1, max_num_batched_tokens=budget,
        max_model_len=total + 2, kv_cache_memory_bytes=args.kv_cache_mib * 1024**2,
    )
    apply_extensible_kv_cache_policy(llm_kwargs, default=False)
    with tempfile.TemporaryDirectory(prefix="v41-profile-") as folder:
        Path(folder, "config.json").write_text(json.dumps(compact))
        with _native_dummy_load(config["text_config"]["engram_layer_ids"], text["engram_layer_ids"]):
            llm = LLM(model=folder, **llm_kwargs)
        engine = llm.llm_engine
        if engine.vllm_config.model_config.dtype != torch.bfloat16:
            raise ValueError("V4.1 layer acquisition requires BF16 activations")
        runner = engine.model_executor.driver_worker.model_runner
        roots = roots_from_runner(runner, sampler_adapter=wrap_sampler_for_profiling)
        decoders = [m for m in roots["model"].modules() if type(m).__name__ == "DeepseekV4DecoderLayer"]
        if len(decoders) != len(plan["layers"]):
            raise ValueError("Unexpected number of native decoder layers in the worker")
        layers = {id(m): i for m, i in zip(decoders, plan["layers"])}
        if [m.attn.layer_id for m in decoders] != list(range(len(decoders))):
            raise ValueError("Native module order differs from compact layer order")
        host_table_bytes = {}
        for decoder in decoders:
            if decoder.engram is not None:
                table = decoder.engram.embed_tokens
                if not table.cpu_offload or table.weight.device.type != "cpu":
                    raise ValueError("Expected a CPU-offloaded Engram embedding")
                host_table_bytes[layers[id(decoder)]] = table.weight.nbytes + table.weight_scale_inv.nbytes
        target = decoders[plan["layers"].index(plan["layer"])]
        attn = target.attn
        def original(index):
            return None if index is None else plan["layers"][index]
        if (original(attn.kv_source_layer_id), original(attn.index_source_layer_id),
                attn.compress_ratio, getattr(target.engram, "layer_hash_index", None)) != (
                plan["kv_owner"], plan["index_owner"], plan["role"]["compression"], plan["role"]["engram_slot"]):
            raise ValueError("Native cache owners, compression or Engram slot differ from the original layer")
        params = SamplingParams(temperature=0, max_tokens=2, ignore_eos=True, detokenize=False)
        prompt = {"prompt_token_ids": [3 + i % 1000 for i in range(total)]}
        traces = []
        for rep in range(args.iterations + 1):
            engine.add_request(str(rep), prompt, params)
            if args.history:
                scheduler = engine.engine_core.engine_core.scheduler
                for start in range(0, args.history, budget):
                    count = min(budget, args.history - start)
                    positions = []
                    with patch.object(scheduler, "max_num_scheduled_tokens", count), target.register_forward_pre_hook(
                            lambda module, inputs: positions.append(inputs[1])):
                        engine.step()
                    if len(positions) != 1 or positions[0].tolist() != list(range(start, start + count)):
                        raise ValueError("Native prefill did not initialize the requested history")
            for phase, expected in (("prefill", range(args.history, total)), ("decode", range(total, total + 1))):
                # Verify position values outside Kineto; only retain a reference
                # in the hook. A fresh request builds its own packed KV history.
                observed = []
                def observe(module, inputs):
                    observed.append(inputs[1])
                    if target.engram is not None and inputs[7] is None:
                        raise ValueError("Native Engram hashes are absent from the measured forward")
                with target.register_forward_pre_hook(observe):
                    if rep == 0:
                        outputs = []
                        with target.register_forward_hook(lambda m, a, r: outputs.append(r[0])):
                            engine.step()
                        if len(outputs) != 1 or not torch.isfinite(outputs[0]).all().item():
                            raise ValueError("Nonfinite representative layer warmup")
                    else:
                        result = collect(roots, 1, lambda _: engine.step(), capture_catalog, scope_contexts=contexts)
                if len(observed) != 1 or observed[0].tolist() != list(expected):
                    raise ValueError("Native scheduler did not execute the requested positions")
                if rep:
                    traces.append(dict(phase=phase, history=expected.start,
                                       repetition=rep, **_layer_rows(result, layers, plan["layer"], catalog)))
            if engine.has_unfinished_requests():
                raise ValueError("Expected a single prefill and a single decode step")
        return dict(attention_backend=type(attn).__name__, cache_dtype=attn.kv_cache_dtype,
                    runner=type(runner).__module__ + "." + type(runner).__name__, history=args.history,
                    kv_budget_bytes=args.kv_cache_mib * 1024**2, physical_tp=1,
                    engram_host_table_bytes=host_table_bytes,
                    tokenizer=args.tokenizer or model, traces=traces, resident_memory=memory_snapshot())


def _routed_expert_class(method, config):
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEActivationFormat, FusedMoEExpertsModular,
    )
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        _backend_activation_key, backend_to_kernel_cls,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Static
    from .moe_expert_region import supports_standard_activation

    standard = FusedMoEActivationFormat.Standard
    selected = method.experts_cls
    if selected is not None and issubclass(selected, FusedMoEExpertsModular):
        if supports_standard_activation(selected, standard):
            return selected

    # The selected backend can expose a separate entry point for pre-routed tokens.
    backend = method.mxfp4_backend
    for candidate in backend_to_kernel_cls(backend):
        if issubclass(candidate, FusedMoEExpertsModular) and supports_standard_activation(candidate, standard):
            supported, _ = candidate.is_supported_config(candidate, config, kMxfp4Static,
                                                         _backend_activation_key(backend), standard)
            if supported:
                return candidate
    raise NotImplementedError(f"Native MXFP4 backend {backend} has no compatible standard pre-routed expert entry point")


def measure_experts(args, config, plan):
    import torch
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig, FusedMoEParallelConfig, get_routing_method_type)
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        convert_weight_to_mxfp4_moe_kernel_format, make_mxfp4_moe_quant_config,
    )
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.v1.worker.workspace import init_workspace_manager
    from .eager_measurement import extract_eager_forwards
    from .moe_expert_region import NativeExpertRegion
    from .moe_live_region import _tensors, tensor_bytes
    from .skew_measurement import MARKER
    from ..moe_deployment import MoeTarget
    from ..moe_geometry import ExpertPlacement

    text = config["text_config"]
    target = MoeTarget(**plan["target"])
    e, k = plan["global_experts"], plan["top_k"]
    device = torch.device("cuda", torch.cuda.current_device())
    cfg = FusedMoEConfig(num_experts=e, experts_per_token=k, hidden_dim=text["hidden_size"],
                         intermediate_size=text["moe_intermediate_size"], num_local_experts=e,
                         num_logical_experts=e, activation=MoEActivation.from_str(text["hidden_act"]),
                         device=device, moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
                         routing_method=get_routing_method_type(text["scoring_func"], k,
                                                                text["norm_topk_prob"], None, True),
                         in_dtype=torch.bfloat16, router_logits_dtype=torch.float32,
                         swiglu_limit=text["swiglu_limit"], max_num_tokens=args.tokens)
    cfg, placement = target.resolve(cfg, args.tokens)
    method = Mxfp4MoEMethod(cfg)
    backend = method.mxfp4_backend
    experts_cls = _routed_expert_class(method, cfg)
    geometry = method.maybe_roundup_sizes(cfg.hidden_dim, cfg.intermediate_size_per_partition,
                                          cfg.in_dtype, cfg.moe_parallel_config)
    if geometry != (cfg.hidden_dim, cfg.intermediate_size_per_partition):
        raise ValueError("Target requires hidden or intermediate padding")
    layout = ExpertPlacement(e, k, target.ep, target.rank)
    mapping = placement["expert_map"]
    if (len(layout.local_global_ids) != cfg.num_local_experts
            or (mapping is not None and tuple(mapping) != layout.expert_map)):
        raise ValueError("Local expert placement disagrees with native vLLM")

    class RankExperts(NativeExpertRegion):
        def __init__(self):
            self.config = cfg
            self.device = device
            self.mapping = None if mapping is None else torch.tensor(mapping, dtype=torch.int32, device=device)
            layer = torch.nn.Module()
            layer.swiglu_limit = cfg.swiglu_limit
            with torch.device(device):
                method.create_weights(layer, cfg.num_local_experts, *geometry, cfg.in_dtype,
                                      weight_loader=default_weight_loader)
            _fill_experts(layer)
            self.w13, self.w2, s13, s2, _, _ = convert_weight_to_mxfp4_moe_kernel_format(
                backend, layer, layer.w13_weight, layer.w2_weight, layer.w13_weight_scale,
                layer.w2_weight_scale, activation=cfg.activation)
            quant = make_mxfp4_moe_quant_config(backend, s13, s2, swiglu_limit=cfg.swiglu_limit, layer=layer)
            self.experts = experts_cls(cfg, quant)
            self.experts.keep_constants(layer)
            self.experts.process_weights_after_loading(layer)
            self._bind_kernel()

    init_workspace_manager(device)
    with torch.inference_mode():
        region = RankExperts()
        ids = torch.tensor(layout.balanced_route(args.tokens, plan["active_experts"], plan["assignments"]),
                           dtype=torch.int32, device=device)
        weights = torch.full(ids.shape, text["routed_scaling_factor"] / k, dtype=torch.float32, device=device)
        gen = torch.Generator(device=device).manual_seed(1234)
        hidden = torch.randn((args.tokens, cfg.hidden_dim), device=device, dtype=cfg.in_dtype, generator=gen)
        compute = region.bind(hidden, ids, weights)
        for _ in range(3):
            output = compute()
        if not torch.isfinite(output).all().item():
            raise ValueError("Nonfinite native expert output")
        local_rows = torch.ones_like(ids[:, 0], dtype=torch.bool) if mapping is None else (
            region.mapping[ids.long()] >= 0).any(dim=1)
        if not torch.equal(output.ne(0).any(dim=1), local_rows):
            raise ValueError("Native output does not match the local/remote routing mask")
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                 torch.profiler.ProfilerActivity.CUDA]) as kineto:
            for i in range(args.iterations):
                with torch.profiler.record_function(MARKER + str(i)):
                    compute()
        timings = extract_eager_forwards(kineto.profiler.kineto_results, args.iterations)
    return dict(region="post-dispatch routed experts", physical_devices=1, transport="none",
                backend=backend.name, expert_class=type(region.experts).__name__, global_to_local=mapping,
                w13_shape=list(region.w13.shape), w2_shape=list(region.w2.shape),
                processed_weight_and_scale_bytes=tensor_bytes(_tensors((
                    region.w13, region.w2, region.experts.w1_scale, region.experts.w2_scale))),
                input_dtype=str(cfg.in_dtype), activation=cfg.activation.value, swiglu_limit=cfg.swiglu_limit,
                weight_format="MXFP4", timings=timings, resident_memory=memory_snapshot())
