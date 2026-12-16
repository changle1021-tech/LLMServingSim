# scripts

Shared environment, build and resource-safety entry points. Module-specific run scripts
(e.g. `profiler/profile.sh`, `bench/bench.sh`, `workloads/examples/*.sh`)
live with their module.

## Files

| File | Purpose |
| --- | --- |
| `docker-vllm.sh`  | Launch the vLLM CUDA 13.2 container (profiler + bench + workloads.generators). Mounts the repo as `/workspace`, defaults to `vllm/vllm-openai:v0.35.0` (override with `VLLM_IMAGE`), installs `datasets`, `matplotlib`, and `pandas`, and applies `scripts/patches/`. |
| `docker-sim.sh`   | Launch the simulator Docker container (ASTRA-Sim + sim Python deps). Runs `sim-container-init.sh` on start to prepare Chakra and backends. |
| `sim-container-init.sh` | Container bootstrap script called by `docker-sim.sh` to install missing Python deps, Chakra, and C++ backends. |
| `setup-sim.sh`    | Bare-metal simulator setup: creates a project-local `conda-forge` toolchain and Python 3.10 environment under `.sim-env/`, installs dependencies, runs `compile.sh`, and verifies build artifacts. |
| `install-vllm.sh` | Bare-metal vLLM 0.35.0 install into the repository's `.venv` (default Python 3.14, `--torch-backend cu132`; override with `PYTHON_VERSION` / `TORCH_BACKEND`). Installs the same extras and applies the same source patches as Docker. |
| `compile.sh`      | Install the Chakra trace converter and build ASTRA-Sim backends (`analytical`, `ns3`, or `all`). Rerun after any change under `astra-sim/`, including `llm_converter.py`. |
| `monitor_run.py` | Run one command with process-tree RSS, host-memory, swap-growth and timeout guards; write CSV telemetry and a JSON completion summary. Optional GPU telemetry targets one explicit physical UUID. |
| `profile-qwen3-30b-ep4-parallel.sh` | Collect the Qwen3 TP1/DP4/EP4 and TP2/DP2/EP4 slices using up to four visible devices. With a single visible device it runs the slices serially. Set `HW` for the bundle label and optionally set `GPU_IDS` to choose devices. |
| `ns3-network-plots.py` | Read retained ns-3 network monitor CSVs and generate offline interactive port-throughput, utilization and configured-QP-rate charts. Uses the Python standard library. See the [monitoring guide](../docs/docs/simulator/ns3-backend.md#network-monitoring). |
| `ns3-dashboard.py` | Generate one offline interactive HTML dashboard with communication, configuration and packet-trace charts from an ns-3 run. Optional NumPy acceleration with a standard-library fallback. |
| `comm-plots.py` | Unified plotting entry point for ns-3 serving communication results. From one `ns3/output/` directory it regenerates the interactive HTML plots (`ns3-network-plots.py`) and PNG figures for the GPU-pair matrix, FCT analysis and link-load grouping. |
| `comm-plots-extra.py` | Complementary numbered PNG figures (utilization heatmap, FCT slowdown vs size/start, message-size spectrum, GPU-pair matrix over time, cumulative bytes, traffic split, per-link ranking, TTFT/TPOT timeline, serving latency/TTFT CDF comparison). Reuses the readers from `comm-plots.py`. |

### ns-3 dashboard

Build a self-contained HTML report from a retained run directory (or its
`ns3/output/` directory):

```bash
python3 scripts/ns3-dashboard.py results/my_run
python3 scripts/ns3-dashboard.py results/my_run --window-ms 10
python3 scripts/ns3-dashboard.py results/my_run --compare-serving-csv results/other_run.csv
python3 scripts/ns3-dashboard.py results/my_run --compare-config-dir configs/cluster
python3 scripts/ns3-dashboard.py configs/cluster/example.json --output example-dashboard.html
python3 scripts/ns3-dashboard.py results/my_run --trace-engine numpy
```

The first build downloads ECharts 5.6.0 and Dagre 1.1.5, verifies both
SHA-256 hashes, and embeds both assets in the report. For an offline build,
pass local pinned assets with `--echarts-js /path/to/echarts.min.js` and
`--dagre-js /path/to/dagre.min.js`. Large `mix.tr` files are scanned in
bounded chunks; summaries are cached under `.dashboard-cache` using source
identity. The 62.6 GiB packet trace is streamed once and is never embedded in
the report. `--trace-engine auto|python|numpy` selects the parser: `auto` is the
default and uses NumPy when available, otherwise the standard-library Python
parser; `python` forces the fallback and `numpy` requests the optional
accelerator. Use `--skip-trace` to omit
trace charts or `--trace-limit N` to make an explicitly partial report.

`--window-ms` sets the temporal window length in milliseconds (positive decimal;
default `100`). It is both the finest retained width and the initial webpage
window. The page offers coarser integer multiples of that width; changing the
selection takes effect on **Apply**. It cannot show finer detail than the
generated width. The trace summary cache keys on the trace, FCT and node
coverage source identities plus the window size. It retains packet statistics
and port active-flow union durations. Coarsening re-bins these summaries by
summing union-occupancy time and the corresponding denominator; it redraws
visible charts without rescanning `mix.tr`. The number of windows is inferred
from the total duration, and the last window may be shorter.

Port utilization is the union of observed participating completed-flow
lifetimes, `[start, start + FCT)`, divided by the selected full time interval.
Packet gaps inside a flow lifetime count as occupied. Directional port
participation is inferred from UDP transmit/receive events plus reversed
ACK/NACK traffic. Complete, matching FCT and trace coverage are required for
utilization; missing FCT or partial/missing trace coverage is unknown, not zero. Fabric summaries include GPU-side GPU-to-switch ports only; transit
switch-to-switch ports are excluded.

Charts include all entities matching the selected filters, without Top-N or
fixed node, link, endpoint, or group limits. Flow scatter/detail and request
plots retain all valid records by default. `--max-flow-samples` and
`--max-request-samples` optionally enable reservoir sampling; aggregates still
include all flows, while histogram CDFs are logarithmic approximations. Packet
traces remain summarized rather than embedded as raw events. Flow detail filters for
source/destination node and port, message size, FCT, flow start and slowdown apply only
to the flow table. Scatter plots keep coordinates in packed numeric buffers and
format flow descriptions only on hover. Unchanged selections reuse the prepared
data; scrolling back to a chart does not rebuild it or resize it unless its
dimensions changed. Detail pagination also reuses the current filtered rows.
The sidebar switches between separate sections, including Serving requests.
Only the selected section is visible; the shared filters remain available.
Section links retain their URL fragment for direct links and browser history,
and switching sections preserves chart instances and filter values.
The TP/PP/DP/EP matrix shows groups only when they have more
than one actual member. Legends wrap within each panel and provide per-panel and
global show/hide controls. Physical topology links show both endpoint port
numbers, preserve parallel-link port pairs, and let you select a port by
clicking its label. Numbers follow native topology installation order and are
checked against monitor port metadata when available. Message-size charts retain exact size/count/byte
aggregates and rebuild their logarithmic display bins as you zoom, down to
integer-byte intervals. Zooming and dragging the size range uses only embedded
summaries; it does not read the original trace.

## Typical first-time setup

Inside Docker (recommended):

```bash
./scripts/docker-vllm.sh   # for profiling, benchmarking, dataset generation
./scripts/docker-sim.sh    # for simulation
./scripts/compile.sh       # one-time ASTRA-Sim + Chakra build (inside docker-sim)
```

Bare metal (vLLM side only):

```bash
./scripts/install-vllm.sh
source .venv/bin/activate
```

Run `bench/bench.sh` after entering the vLLM container or activating the venv;
the benchmark template uses the current environment's `python3` and does not
launch Docker or activate an environment itself.

The installer selects the versioned vLLM wheel index for `TORCH_BACKEND`.
CUDA 13.2 uses uv's `--torch-backend cu132`; `TORCH_BACKEND=cu130` uses the
matching PyPI PyTorch packages. Use a compatible NVIDIA driver. Docker remains the
reference environment; a successful dependency installation does not establish
model/backend acquisition coverage.

The retained MiniMax-M3 MTP namespace patch prevents target/drafter layer-name
collisions when present upstream and is a no-op if already separated upstream.
The DeepSeek-V4.1 patch keeps decoder replay disabled in representative stacks
that have no compressed KV sources.
Step-shape logging (`VLLM_STEP_SHAPE_LOG`) targets Model Runner V2 (the sole
GPU runner in vLLM 0.35.0+) and remains an explicitly optional CPU-entry
diagnostic, not a GPU timer. Gate statistics are enabled by
`bench --record-gate-stats` or `VLLM_MOE_ACTIVATED_LOG`, require eager execution,
and cover modular routers rather than every MoE backend. Both observers are
disabled by default. Recorded profile bundles and benchmark truths retain their
original versions; changing the launcher does not remeasure or certify them on
vLLM 0.35.0.

## Editing notes

For an existing clone, run `git submodule update --init --recursive` before
`./scripts/compile.sh`. The compile script builds and installs the checked-out
ASTRA-Sim and Chakra revisions; it does not fetch newer submodule commits.

Resource limits are configurable; choose them for the host rather than assuming
the defaults fit every machine. See `python3 scripts/monitor_run.py --help`.
Logs must use a fresh path. The watchdog stops its own command and descendants,
not unrelated workloads; container memory limits remain the hard backstop.
GPU telemetry does not reserve devices or check whether another user owns them.
All watchdog options and their defaults are listed in the
[resource-safety reference](../docs/docs/profiler/running.md#resource-safety).

| Group | Watchdog options |
| --- | --- |
| Output | `--output` (required; fresh CSV path) |
| Memory guards | `--max-rss-gib`, `--min-available-gib`, `--max-swap-growth-gib` |
| Timing | `--interval`, `--timeout` |
| GPU telemetry | `--gpu-uuid` and `--max-gpu-temp-c` (supply together) |

Place the child command after `--`.
Before a long skew sweep, preview coverage with `profiler plan-skew`, verify
exclusive GPU availability, and run the acquisition under explicit memory limits.

- Export `HF_TOKEN` in your shell when gated/private resources require it;
  `docker-vllm.sh` forwards the variable. Do not put credentials in the script.
- All GPUs are exposed by default. Select only allocated devices with, for
  example, `VLLM_GPUS='"device=0,1"' ./scripts/docker-vllm.sh`.
- `bench validate` is CPU-only and works in the simulator environment.
  Only recording new vLLM runs requires the GPU environment.
- `docker-sim.sh` includes SciPy for new three-axis native MoE interpolation.
  Its triangulation is prepared at table load; no GPU is needed for lookup.
