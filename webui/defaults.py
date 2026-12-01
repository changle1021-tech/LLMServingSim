"""Default RunSpec preset: 16 GPUs across 2 nodes (intra-node NVLink, inter-node RDMA)."""

from __future__ import annotations

from typing import Any


def _default_npu_mem_for_hardware(
    hardware: str, fallback: dict[str, float | int]
) -> dict[str, float | int]:
    """Resolve default ``npu_mem`` from ``profiler/perf/<hardware>/hardware.yaml``."""
    try:
        from serving.core.hardware_defaults import load_hardware_yaml
        from .meta import _extract_npu_mem_defaults

        loaded = load_hardware_yaml(hardware)
        if isinstance(loaded, dict):
            extracted = _extract_npu_mem_defaults(loaded)
            if extracted:
                return extracted
    except Exception:
        pass
    return dict(fallback)


def build_default_16gpu_2node_spec() -> dict[str, Any]:
    """Return a complete, validated 16-GPU / 2-node RunSpec preset.

    Topology:
      - 2 nodes, 8 GPUs per node (NPUs 0..7 on Node 0, NPUs 8..15 on Node 1)
      - 1 instance per node (TP=2, PP=4, EP=4, DP group "A") -> 16 GPUs total
      - Intra-node: NVSwitch (switches 16, 17) with 3600 Gbps / 250 ns ``nvlink``
      - Inter-node: RDMA leaf-spine (leaves 18, 19; spines 20, 21) with 200 Gbps / 500 ns ``rdma``
    """

    default_hw = "RTXPRO6000"
    default_npu_mem = _default_npu_mem_for_hardware(
        default_hw, {"mem_size": 95, "mem_bw": 1597.6, "mem_latency": 0}
    )

    def _make_instance() -> dict[str, Any]:
        return {
            "model_name": "Qwen/Qwen3-30B-A3B-Instruct-2507",
            "hardware": default_hw,
            "npu_mem": dict(default_npu_mem),
            "num_npus": 8,
            "tp_size": 2,
            "pp_size": 4,
            "ep_size": 4,
            "dp_group": "A",
            "pd_type": None,
        }

    def _make_node() -> dict[str, Any]:
        return {
            "num_instances": 1,
            "cpu_mem": {
                "mem_size": 512,
                "mem_bw": 256,
                "mem_latency": 0,
            },
            "instances": [_make_instance()],
        }

    links: list[dict[str, Any]] = []
    # Intra-node NVLink via per-node NVSwitch (switch 16 for Node 0, switch 17 for Node 1)
    for gpu in range(0, 8):
        links.append({
            "src": gpu,
            "dst": 16,
            "bandwidth_gbps": 3600,
            "latency_ns": 250,
            "link_class": "nvlink",
        })
    for gpu in range(8, 16):
        links.append({
            "src": gpu,
            "dst": 17,
            "bandwidth_gbps": 3600,
            "latency_ns": 250,
            "link_class": "nvlink",
        })

    # Inter-node RDMA host -> leaf (leaf 18 for Node 0, leaf 19 for Node 1)
    for gpu in range(0, 8):
        links.append({
            "src": gpu,
            "dst": 18,
            "bandwidth_gbps": 200,
            "latency_ns": 500,
            "link_class": "rdma",
        })
    for gpu in range(8, 16):
        links.append({
            "src": gpu,
            "dst": 19,
            "bandwidth_gbps": 200,
            "latency_ns": 500,
            "link_class": "rdma",
        })

    # Inter-node RDMA leaf -> spine (spines 20, 21)
    for leaf in (18, 19):
        for spine in (20, 21):
            links.append({
                "src": leaf,
                "dst": spine,
                "bandwidth_gbps": 200,
                "latency_ns": 500,
                "link_class": "rdma",
            })

    cluster: dict[str, Any] = {
        "num_nodes": 2,
        "link_bw": [900, 900, 200],
        "link_latency": [250, 250, 500],
        "ns3": {
            "switches": [16, 17, 18, 19, 20, 21],
            "links": links,
            "max_subflows": 0,
            "pxn": "sender",
            "pxn_chunk": 131072,
            "packet_payload_size": 1000,
            "host_dispatch_latency_ns": 0,
            "dump_routes": True,
            "config": {
                "CC_MODE": 1,
                "HEADROOM_FACTOR": 3,
                "ENABLE_NETWORK_MONITOR": 1,
                "ENABLE_COMM_TRACE": 2,
            },
        },
        "nodes": [_make_node(), _make_node()],
    }

    return {
        "spec_version": 1,
        "name": "dual_node_16gpu_nvlink_rdma",
        "ns3_html_report": True,
        "cluster_ref": "webui_default_16gpu_2node.json",
        "cluster": cluster,
        "fault": {
            "mode": "none",
            "path": None,
            "config": {
                "enabled": False,
                "seed": 1,
                "max_events": 100000,
                "on_partition": "error",
                "allow_cross_tier_fallback": False,
                "rto": {
                    "enabled": True,
                    "ib_timeout": 12,
                    "ib_retry_cnt": 7,
                },
                "faults": [
                    {
                        "id": "rdma_bw_drop",
                        "enabled": True,
                        "target": {"link": [18, 20], "direction": "both"},
                        "effect": {"type": "bandwidth", "bandwidth_gbps": 100},
                        "schedule": {
                            "mode": "window",
                            "start_ns": 10000000,
                            "duration_ns": 5000000,
                        },
                    }
                ],
            },
        },
        "cli": {
            "network_backend": "ns3",
            "max_num_seqs": 128,
            "max_num_batched_tokens": 2048,
            "long_prefill_token_threshold": 0,
            "num_speculative_tokens": 0,
            "spec_acceptance_policy": "FIXED",
            "request_routing_policy": "LOAD",
            "expert_routing_policy": "BALANCED",
            "enable_block_copy": True,
            "enable_prefix_caching": True,
            "enable_chunked_prefill": True,
            "prefix_storage": "None",
            "reserve_full_isl": True,
            "async_scheduling": True,
            "npu_memory_utilization": 0.9,
            "keep_inputs": True,
            "log_interval": 1.0,
            "log_level": "WARNING",
        },
        "workload": {
            "dataset": "workloads/example_trace.jsonl",
            "num_reqs": 2,
        },
        "monitor": {
            "enabled": False,
            "max_rss_gib": 48,
            "min_available_gib": 16,
            "timeout_s": 7200,
        },
    }
