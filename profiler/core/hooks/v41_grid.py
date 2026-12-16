"""Scheduled eager batches for the V4.1 representative-layer grid."""

from collections import Counter
from contextlib import contextmanager
from itertools import count
import json
import tempfile
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from .v41_acquisition import _native_dummy_load, require_cuda
from ..v41_operators import compact_config


@contextmanager
def engine_for(args, plan, *, components=False):
    from vllm import LLM
    from ..config import HOST_ENGINE_DEFAULTS, apply_extensible_kv_cache_policy
    from ..engine import _profile_engine_overrides, probe_limits
    # Resolve the worker extension before substituting the native V4.1 loader.
    from . import extension  # noqa: F401

    torch, _ = require_cuda()
    config = args.model_config
    compact = compact_config(config, plan)
    kwargs = dict(HOST_ENGINE_DEFAULTS)
    kwargs.pop("hf_overrides")
    kwargs.update(_profile_engine_overrides(args))
    if args.max_model_len is None:
        requested = args.attention_max_kv or 0
        kwargs["max_model_len"] = min(config["text_config"]["max_position_embeddings"],
                                      max(8192, requested + kwargs["max_num_batched_tokens"] + 1))
    kwargs["max_num_batched_tokens"] += kwargs["max_num_seqs"]
    kwargs.update(tokenizer=args.model, enable_chunked_prefill=True, async_scheduling=False,
                  distributed_executor_backend="uni", worker_extension_cls="profiler.core.hooks.extension.Extension")
    # Leave room for independent expert banks in the conditioning sweep.
    # The ordinary profiler's default KV remainder would claim that memory.
    if components or args.gpu_memory_utilization is None:
        kwargs["kv_cache_memory_bytes"] = 1024**3
    apply_extensible_kv_cache_policy(
        kwargs, args.enable_extensible_kv_cache, default=False
    )
    with tempfile.TemporaryDirectory(prefix="v41-grid-") as folder:
        Path(folder, "config.json").write_text(json.dumps(compact))
        with _native_dummy_load(config["text_config"]["engram_layer_ids"],
                                compact["text_config"]["engram_layer_ids"]):
            llm = LLM(model=folder, **kwargs)
        if llm.llm_engine.vllm_config.model_config.dtype != torch.bfloat16:
            raise ValueError("V4.1 layer acquisition requires BF16 activations")
        yield llm, kwargs, probe_limits(llm, args)
        # The owner process exits after this stack, releasing pinned tables,
        # runner globals and the CUDA allocator together.


class ScheduledCapture:
    def __init__(self, llm, plan):
        from .activity_collector import roots_from_runner
        from .sampler_shim import wrap_sampler_for_profiling
        self.engine = llm.llm_engine
        self.scheduler = self.engine.engine_core.engine_core.scheduler
        runner = self.engine.model_executor.driver_worker.model_runner
        self.roots = roots_from_runner(runner, sampler_adapter=wrap_sampler_for_profiling)
        decoders = [m for m in self.roots["model"].modules() if type(m).__name__ == "DeepseekV4DecoderLayer"]
        layers = plan["layers"]
        if [m.attn.layer_id for m in decoders] != list(range(len(layers))):
            raise ValueError("Unexpected native V4.1 decoder stack")
        self.decoder_ids = dict(zip(map(id, decoders), layers))
        self.target = decoders[layers.index(plan["layer"])]
        self.plan = plan
        attn = self.target.attn
        owners = [layers[i] if i is not None else None for i in (attn.kv_source_layer_id, attn.index_source_layer_id)]
        if owners != [plan["kv_owner"], plan["index_owner"]] or attn.compress_ratio != plan["role"]["compression"]:
            raise ValueError("Native V4.1 attention role differs from the requested original layer")
        engram = self.target.engram
        if (getattr(engram, "layer_hash_index", None) != plan["role"]["engram_slot"]
                or engram is not None and engram.embed_tokens.weight.device.type != "cpu"):
            raise ValueError("Engram slot or host offload differs from the source layout")
        self.ids = count()
        config = self.engine.vllm_config.model_config.hf_config
        self.text_vocab_end = min(config.image_token_id, config.vocab_size)

    @contextmanager
    def query(self, shot):
        """Build each request's real KV history, then schedule all queries together.

        Park running requests while preparing their peers. Their allocated pages
        and request states remain owned by the scheduler. Check its exact native
        request IDs, query lengths and positions before accepting any timing.
        """
        from vllm import SamplingParams
        scheduler = self.scheduler
        parked, external, expected, fresh = [], [], {}, []
        try:
            for i, (q, h) in enumerate(shot.requests):
                decode = i >= shot.n_prefill and h > 0
                if decode and q != 1:
                    raise ValueError("V4.1 target-only capture requires single-token decode")
                length = h if decode else h + q
                # Independent, reproducible text prefixes exercise different Engram buckets.
                rng = Random(i)
                prompt = {"prompt_token_ids": [rng.randrange(3, self.text_vocab_end) for _ in range(length)]}
                params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=2 if decode else 1,
                                        detokenize=False)
                request = str(next(self.ids))
                external.append(request)
                if not h:
                    fresh.append((request, prompt, params, q))
                    continue
                internal = self.engine.add_request(request, prompt, params)
                expected[internal] = (q, h)
                done = 0
                while done < h:
                    budget = min(h - done, scheduler.max_num_scheduled_tokens)
                    with patch.object(scheduler, "max_num_scheduled_tokens", budget):
                        self.engine.step()
                    if len(scheduler.running) != 1 or scheduler.running[0].request_id != internal:
                        raise ValueError("History request was preempted or completed early")
                    advanced = scheduler.running[0].num_computed_tokens
                    if not done < advanced <= h:
                        raise ValueError("History prefill crossed the requested query boundary")
                    done = advanced
                parked.append(scheduler.running.pop())
            scheduler.running.extend(parked)
            parked.clear()
            for request, prompt, params, q in fresh:
                internal = self.engine.add_request(request, prompt, params)
                expected[internal] = (q, 0)

            observed = []
            schedule = scheduler.schedule
            def checked_schedule(*args, **kwargs):
                output = schedule(*args, **kwargs)
                before = {r.req_id: r.num_computed_tokens for r in output.scheduled_new_reqs}
                cached = output.scheduled_cached_reqs
                before.update(zip(cached.req_ids, cached.num_computed_tokens))
                observed.append({rid: (n, before[rid]) for rid, n in output.num_scheduled_tokens.items()})
                return output
            with patch.object(scheduler, "schedule", checked_schedule):
                yield self.engine.step
            if observed != [expected]:
                raise ValueError(f"Native scheduler changed the V4.1 shot: {observed} vs {expected}")
        finally:
            scheduler.running.extend(parked)
            if external:
                self.engine.abort_request(external)

    def measure(self, shot, catalog, scopes, local, shared, iterations):
        import torch
        from .activity_collector import collect
        from ..v41_tables import captured_times

        outputs, positions, hashes = [], [], []
        def observe(module, inputs, output):
            outputs.append(output[0])
            positions.append(inputs[1])
            hashes.append(inputs[7] is not None)
        with self.query(shot) as fire, self.target.register_forward_hook(observe):
            fire()
        expected = Counter(p for q, h in shot.requests for p in range(h, h + q))
        if (len(outputs) != 1 or Counter(positions[0].tolist()) != expected
                or not torch.isfinite(outputs[0]).all().item()
                or self.target.engram is not None and not hashes[0]):
            raise ValueError("V4.1 warmup positions, Engram inputs or finite output control failed")
        outputs.clear()
        positions.clear()
        rows = []
        for _ in range(iterations):
            with self.query(shot) as fire:
                result = collect(self.roots, 1, lambda _: fire(), catalog, scope_contexts=scopes)
            rows.append(captured_times(result, self.decoder_ids, self.plan["layer"], local, shared))
        return {key: mean(row[key] for row in rows) for key in rows[0]}
