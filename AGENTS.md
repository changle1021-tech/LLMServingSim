# AGENTS.md

Guidelines for AI coding agents working in `LLMServingSim-ns3`.

## Project Context

LLMServingSim 2.0 is a cycle-level LLM serving simulator combining a Python
frontend (`serving/`, run via `python -m serving`) with an ASTRA-Sim C++
backend supporting both analytical and ns-3 packet-level network simulation.
`profiler/` collects per-hardware vLLM kernel latencies; `bench/` runs vLLM
end-to-end to validate simulator accuracy.

### Repository structure

```text
LLMServingSim/
├── serving/                  # Simulator (`python -m serving`)
│   ├── __main__.py           # Entry point + main simulation loop
│   ├── core/                 # Scheduler, memory, trace/graph gen, IPC, ns-3/ASTRA config
│   ├── run.sh                # Feature examples (menu, not a test suite)
│   ├── validate.sh           # Regression suite vs validate-baselines.txt + bench/examples
│   └── validate-baselines.txt
├── configs/
│   ├── cluster/              # Hardware, memory, parallelism, and ns-3 topology configs
│   ├── model/                # Native-class-compatible HF model configs
│   └── pim/                  # PIM configs (DRAMSim3 INI)
├── workloads/                # Request trace datasets (.jsonl) + generators/
├── profiler/                 # vLLM layerwise profiler (`python -m profiler`)
│   ├── core/                 # Runner, categories, stack.py, catalog_path.py, skew, hooks/
│   ├── models/               # Architecture YAMLs keyed verbatim by HF `model_type`
│   └── perf/                 # Output: perf/<hw>/<model>/<variant>/tp<N>/*.csv
├── bench/                    # vLLM benchmark + validation (`python -m bench`)
│   ├── core/                 # AsyncLLM runner, recorder, stat_logger, validate, plots
│   └── examples/<hw>/<model>/# Committed reference runs, configs, sim outputs, validation
├── docs/                     # Public Docusaurus docs site (all long-form documentation)
├── scripts/                  # docker-vllm.sh, docker-sim.sh, compile.sh, monitor_run.py, ns3 plots
└── astra-sim/                # ASTRA-Sim + Chakra C++ backend (git submodules)
```

### Simulation & data flow

1. `serving/__main__.py` parses CLI args and cluster config.
2. `config_builder.py` (and `ns3_config.py` for ns-3) generates ASTRA-Sim input files.
3. ASTRA-Sim subprocess starts and communicates with `controller.py` over stdin/stdout IPC.
4. Per iteration: `scheduler.py` forms a batch → `trace_generator.py` looks up profiled latencies (`profiler/perf/.../*.csv`) → `graph_generator.py` converts rows in-process via Chakra `LLMConverter.convert_rows()` to `.et` protobufs → ASTRA-Sim returns cycle count → `scheduler.py` updates request state.

## Code Style & Conventions

- **Python**: 4-space indentation, `snake_case` functions/variables, `PascalCase` classes, relative imports inside `serving/`. Match surrounding file style.
- **CLI flags vs internals**: hyphens for CLI flags (`--cluster-config`), underscores internally (`max_num_seqs`). Reversible booleans use `argparse.BooleanOptionalAction`.
- **Naming & paths**: descriptive `snake_case` JSON filenames; use repo-relative paths (never machine-specific absolute paths).
- **Language**: English only in code, comments, docstrings, and log messages.
- **No `getattr` fallbacks** on `Request` attributes — initialize all fields in `Request.__init__`.

## Architecture Contracts

### Profiler & Model Catalogs (`profiler/`)

- **Catalog naming**: name files verbatim after HF `model_type` (e.g., `deepseek_v32.yaml`, `qwen3_5.yaml`, `glm5_next.yaml`); share compatible implementations via `model_types:` aliases. Two files claiming one `model_type` is an error.
- **Single layer-order schema**: use `blocks:` (keyed by axis: `blocks.attn.<type>`, `blocks.sparse_attn.<type>`, `blocks.mlp.dense|moe`) + `shared:` (`prologue`, `head`). **Never reintroduce `sequence:`.**
- **Per-layer stack resolution**: `profiler/core/stack.py` resolves per-layer block composition from the checkpoint config and is imported by both `profiler/` and `serving/`. Never resolve per-layer properties (e.g., dense vs MoE) once per model.
- **CPU-safe shared helpers**: `profiler/core/stack.py`, `catalog_path.py`, `profiler/models/*.yaml`, `profiler/perf/`, and attention/skew/MoE contract helpers are direct simulator inputs and must remain importable on CPU without vLLM/GPU dependencies.
- **Live profile trees & non-overlap**: write catalogs from live profile dumps (not vLLM source alone). Kineto CUDA activities supply latency; CPU ops establish launch ownership only. Reject overlapping CUDA activity across canonical bindings (e.g., exclude bound sub-modules from `*_glue` wildcards).
- **Llama RoPE**: select the component layout from live profile scopes. The Transformers backend records shared cos/sin preparation in the prologue and the Q/K rotation in each decoder layer. Measure layout members at each TP degree.
- **Single-GPU TP emulation**: profiler boots with `tensor_parallel_size=1` and emulates per-rank shapes via `hf_overrides` (preserving native `head_dim` and sharding `dense_intermediate_size`). Collective timings come from ASTRA-Sim.
- **Acquisition hardware**: use free-form output labels and let vLLM resolve kernels on the visible device. Validate runtime dtype and kernel interfaces without gating execution on a GPU product name.
- **Native MoE activation layout**: the modular and live adapters pass standard token rows. Use vLLM's activation-format compatibility rule when available so kernels that accept standard rows through `PaddedStandard` are admitted.
- **MiniMax-M3 reduced depth**: truncate the decoder's MoE and sparse attention schedules together when materializing the source config. Transformers derives its validated layer types from these lists.
- **Model configs (`configs/model/{org}/{model}.json`)**: retain the native wrapper structure expected by the checkpoint's HF config class (`get_source_config` vs flattened deep-copied `get_config`). Do not flatten/prune families by analogy.

### Simulator, Scheduler & Memory (`serving/`)

- **Unified vLLM V1 scheduler**: one `schedule()` for prefix caching on/off. Phase A serves `running` (preempting only from its tail); Phase B admits `waiting` and is skipped if Phase A preempted.
- **No prefill/decode phase split**: do not reintroduce `Request.is_prefill()`. Requests catch up to `num_tokens_reached` (`num_new = num_tokens_reached - num_computed_tokens`); classify for traces by scheduled token count.
- **Schedule-time accounting & preemption**: advance `num_computed_tokens` at schedule time. In `add_done`, use the retiring batch's computed-token, draft, and preemption snapshots. Wait for stale batches to drain before readmission. Stale P/D prefill outputs cannot trigger handoff, and stale outputs cannot publish or free KV. Never derive sequence length from `num_computed_tokens` — preemption resets it to `0`, and recovery comes from surviving pool block hashes / lower tiers (never add decode-preservation special cases).
- **KV block reuse**: released uncached blocks go to the free-list head and cached blocks to the tail for LRU eviction. Preserve release order within each group.
- **Async scheduling (`--async-scheduling`, default on)**: models one-step stale admission via `_arrival_cutoff` while busy, with a full-horizon retry if lagged Phase B admits nothing.
- **Dtypes come only from model config**: no `--dtype` / `--kv-cache-dtype` simulator flags. Variant resolution (`resolve_variant`) and all five cache dtypes (weights, KV, mamba conv, mamba recurrent, sparse-indexer) derive from the checkpoint config (`memory_model.cache_dtype_bytes`).
- **Explicit `head_dim`**: never assume `hidden_size == num_heads * head_dim`; use `head_dim = config.get('head_dim', n_embd // n_head)`, `q_dim = n_head * head_dim`, `kv_dim = kv_head * head_dim`.
- **Sizing & KV shapes**: every emitted canonical layer must have a sizing formula on its selected path (`memory_model.calculate_sizes` or `component_sizes.py`). `kv_bytes_per_token_per_layer()` distinguishes GQA (TP-sharded), MLA (replicated latent), sparse indexer side cache (replicated), and linear-attention per-sequence state pages (`1 + N` for `none`, `2 + N` for `align` prefix-caching, with block-aligned prefill chunks).
- **Performance DB & lookup**: CSV latencies are in `time_us` (converted to ns at load). Lookups interpolate **linearly** (never log-space), extrapolate above max, clamp below min. Skew calibration uses `runtime-skew-calibration` tables (`profiler refit-skew`).
- **Speculative decoding (`--num-speculative-tokens N`)**: acceptance rate is marginal (`mean_accept_length = 1 + rate * N`, never capped-geometric). Store draft counts on `Batch.spec_scheduled` (never mutable on `Request`), roll back rejected tokens before prefix hashing, clamp overshoot to `output`, and charge `N` drafter passes when MTP modules exist.
- **Acceptance curves**: a per-position curve overrides an aggregate rate, which overrides published defaults. DECAY samples a prefix with one draw per step. Keep measured per-position counters and the CLI output readable by `bench validate`; `bench run` records fixed draft lengths.
- **Agentic sessions**: JSONL `sub_requests[]` with `tool_duration_ns`; `router.py` queues only the first sub-request, releases subsequent ones on completion via `bisect.insort`, and `serving/__main__.py` jumps clock to the next deferred arrival when idle.
- **DeepSeek-V4.1 Flash & GLM-5.3-Flash**: V4.1's H100 grouped profile uses a FlashMLA page pool with private compressor state, SWA recycling, and optional CPU/CXL second-tier prefix pooling; DP=1 uses `deepseek_v41_geometry.cache_bytes` and MXFP4 expert weights (`17/32` B/elem). Both V4.1 and GLM-5.3 register `TraceExecutionContract` entries (mHC `pipeline_transfer_bytes` and `drafter`) and support CXL/CPU second-tier prefix caching, PIM decode attention offload (`indexer_attention` on V4.1; MLA `attention` while preserving NPU KDA `raw_n_decode` on GLM-5.3) with sub-batch interleaving, P/D transfer (Chakra `mla_in_proj`/`kda_core` and `compressed_cache_write`/`swa_rope_cache`), and MTP drafter passes. Both H100 bundles in `profiler/perf/H100/` are explicitly marked `synthetic: true` (roofline estimates, not Kineto-measured). Check each V4.1 native-pool request or session turn against the profile context bound and its peak demand on an empty pool.

### Parallelism, ASTRA-Sim & Chakra

- **Cluster config (`configs/cluster/`)**: `config_builder.py` infers `num_npus = tp_size * pp_size`, checks `pp_size <= num_hidden_layers`, and regenerates `astra-sim/inputs/{network,system,memory}/*` on every run (do not hand-edit generated files).
- **Multi-dim topology & `involved_dim`**: innermost dim first — `[tp, dp]` or `[tp, pp, dp]` when `pp > 1`. TP `ALLREDUCE` scopes to TP dim only; EP scopes to DP (and TP if EP spans GPUs), **never** PP. Encoded as `ALLGATHER:0,1` in traces.
- **Analytical topology selection**: `--network-backend analytical-ca` with `--ca-topology`, and `--network-backend analytical` with `--analytical-topology` (`Switch`, `Ring`, `FullyConnected`, `TwoTierSwitch`). Congestion-aware and `TwoTierSwitch` (using `num_nodes` + `intra_node.link_bw`/`link_latency`) require 1-D topologies; collapse leading size-1 dimensions together with `involved_dim` scopes, per-dim link arrays, and system collective arity while preserving configured collective implementations.
- **ASTRA-Sim collective sizes**: `ALLREDUCE` and `REDUCESCATTER` take the full pre-partition tensor (activation dtype); `ALLGATHER` takes a per-rank local chunk.
- **PP stage cuts**: only cut on transformer-block boundaries (`pp_stage_boundaries` in trace header), never by trace line count (size mismatches silently deadlock ASTRA-Sim send/recv).
- **DP wave sync invariants**:
  - Route new DP batches by `len(batch.fired) == 1`, never by `sys == start_npu`.
  - Never serve a DP batch whose `workload_name` is `None` (ASTRA-Sim hangs on missing workload).
  - Keep `dp_pending` and `dp_ready_workloads` as FIFOs (at `pp_size > 1`, multiple microbatches are in flight).
  - Run `_schedule_existing` before checking `len(inflight) >= pp_size` so `start_npu` can always join.
- **Chakra converter (`llm_converter.py`)**: first layer `input_loc` and last layer (`sampler`) `output_loc` must be `REMOTE:{node_id}` (`LOCAL=1, REMOTE=2, CXL=3, STORAGE=4`). After editing `llm_converter.py`, reinstall Chakra (`cd astra-sim/extern/graph_frontend/chakra && pip3 install .`).

### ns-3 Packet-Network Backend

- **Instance completion**: both analytical and ns-3 drivers share the per-instance rank completion contract — before retiring a tail rank's iteration, verify every rank in that instance is past the target iteration or at it with `is_finished`. Rebuild the ns-3 binary after driver changes.
- **PIM queues**: the analytical memory backend indexes each FIFO by node and channel. All nodes using attention offload must have the same channel count.
- **Backend process I/O**: handle EOF and broken pipes in the controller and keep stderr in the run directory for exit diagnostics.
- **Packet settings (`serving/core/ns3_config.py`)**: pins `CC_MODE` to implemented `RdmaHw` modes (`1, 3, 7, 8, 10`; default DCQCN `1`) and records effective settings in `network_manifest.json`. `ns3.host_dispatch_latency_ns` is refused when any instance uses async scheduling; keep it `0` when comparing against the analytical backend.
- **Network monitoring (`NetworkMonitor.hh`)**: must stay strictly passive (no extra events or idle-advancement changes). Port counters measure PHY/MAC bytes (headers included), not application goodput. Plotting (`scripts/ns3-network-plots.py`) stays independent of simulator Python deps.
- **Passive collective & flow tracing (`CommTrace.hh`, `ns3.config.ENABLE_COMM_TRACE`)**: default `0` (zero overhead); `1` emits `comm_collectives.csv` + `comm_messages.csv` (with aggregated hop paths), `2` adds per-QP `comm_subflows.csv` with read-only ECMP start/end path probes (`SwitchNode::PeekOutDev` + `RdmaHw::m_rtTable`). Must remain strictly passive (no event scheduling or `DataSet::id_auto_increment` perturbation; negative synthetic dataset IDs for P2P sends). `ns3_nccl.py` writes companion `<prefix>.meta.json` flow-graph metadata alongside cached custom `.et` files. WebUI (`webui/comm_trace.py`) indexes traces into run-local `comm_trace.sqlite` and correlates disjoint subgroups by `(group_root, involved_mask, group_seq)`.
- **Link faults (`ns3.fault_injection`)**: `serving/core/ns3_faults.py` accepts either an inline object or an external JSON file path (including via CLI `--ns3-fault-config`), validates orthogonal `target` (`link`/`links`, `direction: "both" | "forward"`) × `effect` (`bandwidth`, `loss`, `delay`, `down` with `hard`/`blackhole`) × `schedule` (`window` / `periodic`) rules, rejects legacy v1 `ns3.faults`, checks 5-axis directed-edge conflicts and `max_events` (default `100,000`), honors `on_partition: "warn" | "error"` (including `link_class`), and emits a fixed 9-column `faults.txt` (`time_ns fault_id action kind direction src dst param1 param2`) plus `fault_injection` manifest metadata. Non-ns3 backends warn and skip when active (silent when `enabled: false`).
  - `LinkFaultInjector` (`ns-3/scratch/fault_injector.h`) queues events `FAULT_PUMP_WINDOW_NS` ahead (default `1 ms`), removes pending timers on `Shutdown()`, logs executed events to 9-column `faults.csv`, and derives per-direction loss/jitter RNG streams deterministically from `FAULT_SEED`.
  - Bandwidth changes update ECN/PFC thresholds (`KMAX_MAP`/`KMIN_MAP`/`PMAX_MAP` covering every target rate; `ReconfigSwitchPort` uses immutable nominal `QbbChannel::GetDelay()`) and restart affected host QPs.
  - `QbbChannel::SetWireDelay` provides per-direction delay/jitter with FIFO delivery ordering; `QbbNetDevice::SetBlackhole` provides orthogonal 100% silent drop without modifying routing tables or `loss` state.
  - Cross-tier fallback on `down(mode="hard")` is disabled by default (`allow_cross_tier_fallback: false`, `FAULT_ALLOW_CROSS_TIER_FALLBACK 0`): `CalculateRoutes()` locks each host pair to its initial tier after topology setup so `nvlink`/`supernode` faults cannot silently fall back to `rdma` unless explicitly opted in.
  - Active faulted runs configure QP ACK timeout from `ns3.fault_injection.rto` (default `ib_timeout=20`, `ib_retry_cnt=7`, mutually exclusive with `ns3.config.IB_*`); `RdmaHw` supports pending partitioned QPs (self-healing on `BringUpLink` or failing via `RDMA retry count exceeded`), and removes RTO events with `Simulator::Remove`. Unfaulted runs keep timeout off.

## Environments, Running & Validation

- **Working directory**: run `python -m serving` from the repository root with **repo-relative** dataset paths (the loader prepends `../` after chdir to `astra-sim/`). Pass an absolute path for `--inputs-root`.
- **Containers**:
  - Simulator (CPU): `scripts/docker-sim.sh` (mounts repo at `/app/LLMServingSim`, builds via `scripts/compile.sh`).
  - vLLM (GPU): `scripts/docker-vllm.sh` (`vllm/vllm-openai:v0.35.0`, Python 3.14 / CUDA 13.2.1, Model Runner V2 only; mounts repo at `/workspace`; set `VLLM_GPUS='"device=2,3"'` to restrict GPUs; export `HF_TOKEN` for gated models). Profiler opts out of extensible KV cache automatically during eager runs when supported and derives Mamba state cache mode from `enable_prefix_caching` when `CacheConfig.mamba_cache_mode` is absent (vLLM PR #63830).
  - Use `scripts/monitor_run.py` for bounded long runs (RSS/memory/timeout guards).
- **Regression & validation commands**:
  1. `./serving/validate.sh` — run after every change touching `serving/` or shared `profiler/` helpers (`--clocks-only`, `--list`, `--update`). Checks exact deterministic clocks (`serving/validate-baselines.txt`) and `bench/examples` md5s.
  2. `./bench/examples/validate.sh` — regenerates `validation/summary.txt` and plots when `sim.csv` changes (commit updated outputs together).
  3. `python -m profiler coverage <model> --hardware <hw>` (in vLLM container) — run after any `profiler/models/*.yaml` edit or vLLM upgrade; catches gaps and over-matches.
- **Bench comparison rules**: default to vLLM's own communication backend (never force NCCL-only); keep `fuse_allreduce_rms=False` and `fuse_gemm_comms=False`; use `bench/core/validate.py::_bench_latencies` for TTFT/TPOT/latency alignment and match saturated KV capacity to per-engine READY block counts (`kv_cache.capacity.per_engine`).

## Documentation & Commit Guidelines

- **README vs `docs/` split**: `README.md` is a minimal front door (Latest News, About, Getting Started, Publications, Citation). Put all detailed guides, CLI flag tables, schemas, and walkthroughs in `docs/` (`docs/AGENTS.md` has site rules).
- **Commit discipline**:
  - Short imperative commit messages; one logical change per commit; **no AI-tool references or attribution trailers**.
  - **Never commit intermediate work** (session notes, scratch scripts, temporary measurements, untracked experiments). Never stage a whole dirty worktree blindly.
  - **Update docs with every commit**: root `README.md`, affected directory READMEs, `AGENTS.md`, `CHANGELOG.md` (regenerate site changelog), and relevant `docs/` pages. Document only final supported behavior and verified limitations.
  - **Submodule push order**: push Chakra → ASTRA-Sim → parent using `git push --recurse-submodules=check`. Rebuild backend and reinstall Chakra after submodule updates.
  - **Changelog**: write one or two short user-facing sentences per entry, at most about six wrapped lines. See the [entry guidelines](docs/docs/contributor/pr-workflow.md#changelog-entries).
  - **PRs**: include the exact validation command, affected simulation modes, config/dataset used, and any output CSV path.

## Common Pitfalls

- Do not reintroduce `sequence:` in catalogs or resolve per-layer properties once per model.
- Do not reuse transformer blocks without keying on `_block_copy_key` (block shape + resolved sequences).
- Do not add a canonical layer without sizing coverage (`calculate_sizes` or `component_sizes.py`).
- Do not forget to reinstall Chakra (`pip3 install .`) after editing `llm_converter.py`, or rebuild ns-3 after editing C++ drivers.
- Do not keep per-batch state (tokens scheduled, spec drafts) on `Request`; snapshot it on `Batch` so `pp_size > 1` stays race-free.
- Do not emit `LOCAL` on the first layer's `input_loc` or last layer's `output_loc` without local offloading configured.
- Do not commit large generated traces/outputs (`--keep-inputs` / `--save-trace-text` can leave gigabytes in `astra-sim/inputs/runs/`).
