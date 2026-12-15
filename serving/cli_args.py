"""CLI argument parser for ``python -m serving``.

Kept free of heavy runtime dependencies so tooling (such as ``webui``) can
introspect CLI flags, defaults, choices, and help text without importing
simulator runtime packages.
"""

from __future__ import annotations

import argparse


if hasattr(argparse, "BooleanOptionalAction"):
    _BooleanOptionalAction = argparse.BooleanOptionalAction
else:
    class _BooleanOptionalAction(argparse.Action):
        """Minimal Python 3.8 fallback for ``argparse.BooleanOptionalAction``."""

        def __init__(self, option_strings, dest, default=None, type=None,
                     choices=None, required=False, help=None, metavar=None):
            _option_strings = []
            for option_string in option_strings:
                _option_strings.append(option_string)
                if option_string.startswith("--"):
                    option_string = "--no-" + option_string[2:]
                    _option_strings.append(option_string)
            super().__init__(
                option_strings=_option_strings,
                dest=dest,
                nargs=0,
                default=default,
                type=type,
                choices=choices,
                required=required,
                help=help,
                metavar=metavar,
            )

        def __call__(self, parser, namespace, values, option_string=None):
            if option_string in self.option_strings:
                setattr(namespace, self.dest, not option_string.startswith("--no-"))

        def format_usage(self):
            return " | ".join(self.option_strings)


def _rate_list(text):
    """argparse type for ``--spec-position-acceptance``: ``0.9,0.8,0.6``."""
    try:
        return [float(part) for part in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected comma-separated rates such as 0.9,0.8,0.6; got {text!r}")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build and return the ``python -m serving`` ArgumentParser."""
    parser = argparse.ArgumentParser(
        prog="python -m serving",
        description="LLMServingSim",
    )

    parser.add_argument(
        "--cluster-config", type=str,
        default="configs/cluster/single_node_single_instance.json",
        help="path to cluster config JSON defining node topology, instance layout, hardware, and memory hierarchy",
    )
    parser.add_argument(
        "--max-num-seqs", type=int, default=128,
        help="maximum number of sequences in a batch (0 = unlimited)",
    )
    parser.add_argument(
        "--max-num-batched-tokens", type=int, default=2048,
        help="maximum number of tokens processed per iteration across all requests (the total token budget). "
        "With chunked prefill, long inputs are split across iterations; "
        "without chunked prefill, this effectively caps max input length",
    )
    parser.add_argument(
        "--long-prefill-token-threshold", type=int, default=0,
        help="per-request token cap per step for chunked prefill (0 = disabled). "
        "Limits how many tokens a single prefill request consumes per iteration, "
        "preventing long prompts from monopolizing the token budget. "
        "When 0, a single prefill can consume the entire budget",
    )
    parser.add_argument(
        "--num-speculative-tokens", type=int, default=0,
        dest="num_speculative_tokens",
        help="speculative decoding draft length N (vLLM's num_speculative_tokens). "
        "0 (default) disables it when no acceptance rate is supplied. "
        "Positive values set N; -1, or 0 with an explicit rate, requests "
        "the published N from configs/spec_decode.json. A missing rate "
        'uses the published acceptance. Override per instance with "num_speculative_tokens"',
    )
    parser.add_argument(
        "--spec-acceptance-rate", type=float, default=None,
        dest="spec_acceptance_rate",
        help="fraction of drafted tokens the target model accepts, so the mean "
        "accepted length is 1 + rate * N. This is the marginal rate every "
        "published source reports, not Leviathan's conditional alpha -- see "
        "serving/core/spec_decode.py. Defaults to the model's published value; "
        "a model with no published value must be given one",
    )
    parser.add_argument(
        "--spec-position-acceptance", type=_rate_list, default=None,
        help="comma-separated per-position acceptance rates, P(accepted >= i) for draft positions "
        "1..N. Rates must be nonincreasing and within [0, 1]. Sets N when --num-speculative-tokens "
        "is 0 or -1. Its mean replaces the aggregate rate. Overrides --spec-acceptance-rate and "
        'the published curve. Override per instance with "spec_position_acceptance"',
    )
    parser.add_argument(
        "--spec-acceptance-policy", type=str,
        choices=["FIXED", "DECAY", "CUSTOM"], default="FIXED",
        dest="spec_acceptance_policy",
        help="how the accepted count is drawn: FIXED (default, every draft "
        "position independently at the pooled rate), DECAY (a prefix drawn from the per-position "
        "rates with one draw per step), CUSTOM (user-defined)",
    )
    parser.add_argument(
        "--request-routing-policy", type=str,
        choices=["LOAD", "SESSION", "RR", "RAND", "CUSTOM"], default="LOAD",
        help="request routing policy across instances: LOAD (vLLM-style weighted least-loaded, default), "
        "SESSION (least-loaded for the first turn, then keep the session on that instance), "
        "RR (round-robin), RAND (random), CUSTOM (requires implementing "
        "the shipped NotImplementedError stub in serving/core/router.py)",
    )
    parser.add_argument(
        "--expert-routing-policy", type=str,
        choices=["BALANCED", "RR", "RAND", "CUSTOM"],
        default="BALANCED",
        help="expert token routing policy for MoE models: "
        "BALANCED (default; analytical pigeonhole approximation of "
        "a trained load-balanced learned gate), "
        "RR (round-robin), RAND (uniform random per token), "
        "CUSTOM (the measured distinct-expert count from "
        "--gate-stats, falling back to BALANCED when none is "
        "given)",
    )
    parser.add_argument(
        "--gate-stats", type=str, default=None,
        help="path to a gate_stats.json (or the bench run "
        "directory holding one) recorded by "
        "`bench run --record-gate-stats`. Read only under "
        "--expert-routing-policy CUSTOM, where it replaces the "
        "uniform-gate closed form with the real gate's "
        "measured distinct-expert count. A "
        "missing, unreadable or mismatched file falls back to "
        "the closed form with a warning.",
    )
    parser.add_argument(
        "--enable-block-copy", action=_BooleanOptionalAction,
        default=True,
        help="Reuse trace rows across matching resolved block/site "
        "sequences. Exact for deterministic BALANCED/RR routing at a "
        "fixed batch shape. RAND reuses a draw and suppresses per-layer "
        "variation; disable when that variation matters. Contextual "
        "profiles disable copying.",
    )
    parser.add_argument(
        "--enable-prefix-caching", action=_BooleanOptionalAction, default=True,
        help="enable prefix caching to reuse KV cache blocks across requests "
        "with shared prefixes (default: enabled). Use --no-enable-prefix-caching to disable",
    )
    parser.add_argument(
        "--enable-chunked-prefill", action=_BooleanOptionalAction, default=True,
        help="enable chunked prefill to split long prefill requests across multiple iterations, "
        "matching vLLM v1 behavior (default: enabled). Use --no-enable-chunked-prefill to disable",
    )
    parser.add_argument(
        "--enable-prefix-sharing", action="store_true", default=False,
        help="enable second-tier prefix cache pooling across instances within a node",
    )
    parser.add_argument(
        "--prefix-storage", type=str, choices=["None", "CPU", "CXL"], default="None",
        help="storage medium for the second-tier prefix cache pool: None (NPU only), CPU, or CXL",
    )
    parser.add_argument(
        "--enable-local-offloading", action="store_true", default=False,
        help="enable weight offloading to local (NPU) memory. "
        "Recommended to disable unless weight memory access is not counted in profiling",
    )
    parser.add_argument(
        "--enable-attn-offloading", action="store_true", default=False,
        help="offload decode attention to PIM (Processing-In-Memory); "
        "prefill attention remains on the NPU",
    )
    parser.add_argument(
        "--enable-sub-batch-interleaving", action="store_true", default=False,
        help="enable sub-batch interleaving to overlap XPU and PIM computation. "
        "Requires attention offloading, PP=1 and graph replay disabled",
    )
    parser.add_argument(
        "--reserve-full-isl", action=_BooleanOptionalAction, default=True,
        help="admit a request only if its whole sequence fits in the KV cache, "
        "not merely its first chunk. Mirrors vLLM's scheduler_reserve_full_isl "
        '(True there too); without it chunked prefill over-admits and thrashes '
        'the KV cache. Override per instance with "reserve_full_isl"',
    )
    parser.add_argument(
        "--async-scheduling", action=_BooleanOptionalAction, default=True,
        help="compose the next batch while the current one is still running, "
        "applying admission lookahead at PP=1 and for scheduler-classified "
        "V2 pipelines. Modeled V1 pipelines already supply the in-flight "
        "window. Idle instances admit current arrivals; the TTFT effect "
        "depends on workload and batching. Override per instance "
        'with "async_scheduling"',
    )
    parser.add_argument(
        "--npu-memory-utilization", type=float, default=0.9,
        help="fraction of NPU memory an instance may use for weights plus "
        "KV cache. Corresponds to vLLM's --gpu-memory-utilization, renamed "
        "because every other memory surface here is NPU-terminology; "
        'override per instance with "npu_mem": {"mem_util": ...}. KV capacity is '
        "(npu_mem * this - model weight); the activation peak and CUDA "
        "context that vLLM also subtracts are not modelled, so the "
        "resulting capacity is an upper bound on vLLM's at the same value",
    )
    parser.add_argument(
        "--block-size", type=int, default=None,
        help="KV cache block size in tokens. When omitted, taken from the "
        "profile bundle's engine_resolved metadata for the selected TP. "
        "An explicit value that differs is allowed with a warning; verify "
        "backend support and profile compatibility. Falls back to 16 when the bundle predates "
        'the field. Override per instance with "block_size"',
    )
    parser.add_argument(
        "--dataset", type=str, default=None,
        help="repository-relative path to a .jsonl request trace. "
        "If None, requests must be added manually in serving/__main__.py",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="path for per-request CSV output with latency metrics (TTFT, TPOT, ITL). "
        "If None, results are printed to stdout only. Supports {run_id} placeholder",
    )
    parser.add_argument(
        "--run-id", type=str, default=None,
        help="unique id for this simulation run. Intermediate ASTRA-Sim inputs are written under "
        "astra-sim/inputs/runs/<run-id>. If omitted, a process-unique id is generated",
    )
    parser.add_argument(
        "--inputs-root", type=str, default=None,
        help="override the root directory for generated ASTRA-Sim inputs. Defaults to "
        "astra-sim/inputs/runs/<run-id>. Explicit relative paths resolve "
        "from astra-sim/; backend logs and temporary memory files stay there",
    )
    parser.add_argument(
        "--save-trace-text", action=_BooleanOptionalAction, default=False,
        help="write each batch's trace as text, for inspection (default: "
        "disabled). Nothing in the pipeline reads it -- the Chakra converter takes "
        "the trace rows directly -- so it is produced only on request, and it is "
        "the only human-readable form of what the simulator emitted. Implies "
        "--keep-inputs, since the text is written into the run directory. Can "
        "leave gigabytes behind on a long run",
    )
    parser.add_argument(
        "--keep-inputs", action=_BooleanOptionalAction, default=False,
        help="keep the generated ASTRA-Sim inputs under "
        "astra-sim/inputs/runs/<run-id> after a successful simulation (default: "
        "disabled). Preserves the Chakra .et workloads and the generated network, "
        "system and memory configs, so a run can be replayed through ASTRA-Sim by "
        "hand. Replaces --cleanup-inputs, whose polarity was inverted",
    )
    parser.add_argument(
        "--skip-prefill", action="store_true", default=False,
        help="legacy flag marking requests past first-token bookkeeping. "
        "Does not skip prompt computation or prepare cached KV; "
        "not a decode-only workload generator",
    )
    parser.add_argument(
        "--num-reqs", type=int, default=0,
        help="number of entries (requests or sessions) to load from the dataset. "
        "For agentic datasets, each entry is a session with multiple sub-requests. "
        "0 = load all entries",
    )
    parser.add_argument(
        "--log-interval", type=float, default=1.0,
        help="interval in seconds between throughput/memory usage log messages",
    )
    parser.add_argument(
        "--log-level", type=str, choices=["WARNING", "INFO", "DEBUG"], default="WARNING",
        help="logging verbosity: WARNING (minimal), INFO (per-iteration details), DEBUG (per-layer memory)",
    )
    parser.add_argument(
        "--network-backend", type=str, choices=["analytical", "analytical-ca", "ns3"], default="analytical",
        help="network simulation backend: analytical (congestion-unaware, fast, default), "
        "analytical-ca (congestion-aware analytical, 1-D topology only), or ns3 (packet network)",
    )
    parser.add_argument(
        "--ca-topology", type=str, choices=["Switch", "Ring", "FullyConnected", "TwoTierSwitch"], default="Switch",
        help="congestion-aware analytical topology type (only used with --network-backend analytical-ca): "
        "Switch (shared central switch), Ring (shared ring links), FullyConnected (private links, no contention), "
        "or TwoTierSwitch (per-node NVLink + leaf-spine fabric; needs 'intra_node' cluster links)",
    )
    parser.add_argument(
        "--analytical-topology", type=str,
        choices=["FullyConnected", "Ring", "Switch", "TwoTierSwitch"], default="FullyConnected",
        help="congestion-unaware analytical topology type (only used with --network-backend analytical): "
        "FullyConnected (private links, default), Ring (shared ring links), Switch (shared central switch), "
        "or TwoTierSwitch (per-node NVLink + leaf-spine fabric; needs 'intra_node' cluster links)",
    )
    parser.add_argument(
        "--ns3-fault-config", type=str, default=None,
        help="path to a standalone ns3.fault_injection JSON file; "
        "overrides ns3.fault_injection in the cluster config",
    )
    parser.add_argument(
        "--validate-only", action="store_true", default=False,
        help="validate cluster, ns-3, fault, and runtime configuration without launching ASTRA-Sim",
    )

    return parser
