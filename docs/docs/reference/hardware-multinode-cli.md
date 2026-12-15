---
title: Multi-node Hardware Profiler
---

# `profiler.hardware_multinode`

Run the hardware profiler across two nodes with `torchrun`. Both nodes must use
the same launch arguments. `--output-dir` may name a shared directory or
separate local directories, but it must be absent on every node before launch.
Replace `fresh_dir` and the RDMA reference path below with the paths for this
run.

On node 0, launch:

```bash
torchrun --nnodes=2 --nproc-per-node=2 --node-rank=0 \
  --master-addr=172.16.30.101 --master-port=19596 \
  -m profiler.hardware_multinode \
  --hardware H100_2x2 --npus 4 --repeats 3 \
  --rdma-reference /path/to/rdma_mapping.json --output-dir fresh_dir
```

On node 1, use the same command and change `--node-rank=0` to
`--node-rank=1`.

All ranks first use Gloo to confirm the run and that `--output-dir` is absent
on every node; only after that preflight do they create it. Each rank writes
`rank_NNN_start.json`, and each node-local rank 0 writes its before/after NIC
snapshots using that rank’s global ID. Global rank 0 alone writes the measured
repeat files, aggregate samples, provenance, final hardware fits, and completion
marker. `--rdma-reference` is optional; when supplied, it checks the current
`NCCL_IB_HCA`, `UCX_NET_DEVICES`, and mounted uverbs devices against the RDMA
mapping recorded by the vLLM launcher, then records the matched mapping. For
the matched experiment described here, pass that run’s `rdma_mapping.json` on
both nodes. A mismatch
refuses the measurement. For example, a reference mapping that selects
`mlx5_2:1` and `mlx5_3:1` measures those selected resources; a reference
containing all NICs likewise measures that full set. The tool does not expand a
reference mapping to all machine NICs.

The global-rank-0 output directory contains the combined tiered summary,
ready-to-merge cluster links, run provenance, and per-tier directories
(`nvlink/` for intra-node and `rdma/` for inter-node):

```text
fresh_dir/
├── hardware.yaml
├── cluster_links.json
├── raw_samples.json
├── provenance.json
├── nvlink/
│   ├── hardware.yaml
│   ├── cluster_links.json
│   ├── raw_samples.json
│   ├── node_NNN_nic_before.json
│   ├── node_NNN_nic_after.json
│   ├── repeat_001/
│   │   └── hardware.yaml
│   └── ...
├── rdma/
│   ├── hardware.yaml
│   ├── cluster_links.json
│   ├── raw_samples.json
│   ├── node_NNN_nic_before.json
│   ├── node_NNN_nic_after.json
│   ├── repeat_001/
│   │   └── hardware.yaml
│   └── ...
└── COMPLETED.json
```

`COMPLETED.json` is written last when the run completes. Failures after output
creation leave `ABORTED_rank_NNN.json`; global rank 0 also writes `ABORTED.json`.
A rejected preflight leaves the output directory uncreated.

The profiler measures hardware operations; it does not run a model or report
end-to-end serving timings. By default, it measures and fits **intra-node
(`nvlink`)** and **inter-node (`rdma`)** tiers separately using independent
NCCL communicators synchronized by Gloo barriers:

- **`nvlink`**: node 0's local GPUs (`ranks = [0, ..., LOCAL_WORLD_SIZE - 1]`,
  requires `LOCAL_WORLD_SIZE >= 2`). Fitted with `npus = LOCAL_WORLD_SIZE`.
- **`rdma`**: one GPU (`local_rank == 0`) per node
  (`ranks = [0, LOCAL_WORLD_SIZE, ...]`, requires `nnodes >= 2`). Fitted with
  `npus = nnodes`.
- **`global`** (optional): pass `--tiers nvlink rdma global` (or
  `--tiers global`) to also measure the combined multi-node group across all
  ranks.

Each tier uses the same Ring fitter as `profiler/core/hardware.py`: it jointly
fits common bandwidth and latency for that tier, then fits each collective's
bandwidth with that tier's shared latency fixed. When both `nvlink` and `rdma`
are measured, the top-level `hardware.yaml` (`defaults`) and
`cluster_links.json` emit 2-D `[nvlink, rdma]` arrays matching ASTRA-Sim's
innermost-first `[intra, inter]` topology dimensions, while `nvlink/hardware.yaml`
and `rdma/hardware.yaml` each remain standalone scalar bundles. Effective tier
parameters describe measured NCCL behavior and are not physical NIC or NVLink
line rates. The original rank-zero CUDA-graph and isolated timing protocol is
preserved.

## Optional operation-specific effective links

The acquisition keeps the per-tier shared-latency rule. An explicit offline
alternative fits both bandwidth and latency independently for each collective
within every measured tier:

```bash
python -m profiler.hardware_multinode_links \
  --hardware-yaml fresh_dir/hardware.yaml --output-dir fresh_links
```

This reads only the completed primitive measurements, uses the original Ring
relative-least-squares fitter on every recorded CUDA-graph sample per tier, and
saves the input/source hashes and residuals in `fresh_links/fit.json` (plus
per-tier `nvlink/` and `rdma/` subdirectories). `fresh_links/cluster_links.json`
contains the simulator cluster fields `link_bw`, `link_latency`, and
`collective_links` as 2-D `[nvlink, rdma]` arrays when both tiers are present
(or scalars when run on a single-tier `hardware.yaml`). Merge those fields into
a copy of the deployment config; retain the original model, memory, and
scheduler settings. This alternative has one latency per operation per tier and
is a different model from the acquisition's shared-latency default. Neither
model establishes end-to-end accuracy until separately validated against a
completed benchmark.
