# LLMServingSim WebUI

Local FastAPI + single-page HTML configuration studio and simulation run manager.

## Quickstart (inside simulator container)

1. Launch the simulator container with loopback port forwarding:

```bash
SIM_WEBUI_PORT=8765 scripts/docker-sim.sh
```

2. Inside the container (from the repo root `/app/LLMServingSim`), start WebUI:

```bash
python3 -m webui --host 0.0.0.0 --port 8765 --max-concurrent 8
```

3. Open `http://127.0.0.1:8765` in your host browser.

> **Security**: `SIM_WEBUI_PORT` binds strictly to `127.0.0.1` on the host. Never expose WebUI directly to untrusted networks.

## Features

- **Unified configuration editor**: Cluster/nodes/instances, ns-3 topology & `CC_MODE`, `ns3.fault_injection` rules, auto-rendered CLI flags (introspected from `serving/cli_args.py`), workload selector, and `scripts/monitor_run.py` watchdog settings.
- **Authoritative validation**: Reuses `serving/core` (`config_builder`, `ns3_config`, `ns3_faults`, `hardware_defaults`) without launching ASTRA-Sim.
- **Safe storage**: Downloads configs or saves snapshots to `webui_runs/saved/` without mutating `configs/cluster/`.
- **Run manager**: Configurable concurrency (default `8`, adjustable at runtime), FIFO queue, live SSE stdout/stderr log streaming, process-tree cancellation, CSV latency summary (TTFT/TPOT/ITL/E2E), artifact browser, and `scripts/ns3-network-plots.py` integration.

## Tests

```bash
python3 -m unittest webui.tests.test_webui -v
```
