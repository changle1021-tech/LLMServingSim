"""Configuration validation adapter for WebUI.

Prefers authoritative validation using ``serving.core`` (when running inside the
simulator environment with all dependencies installed), and falls back to
structural + core constraint checks when running on a minimal host Python.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
from pathlib import Path
from typing import Any

_VALID_CC_MODES = {1, 3, 7, 8, 10}
_VALID_FAULT_EFFECTS = {"bandwidth", "loss", "delay", "down"}
_VALID_DOWN_MODES = {"hard", "blackhole"}


def _load_model_config(repo_root: Path, model_name: str) -> dict[str, Any] | None:
    candidate = repo_root / "configs" / "model" / f"{model_name}.json"
    if not candidate.is_file():
        return None
    try:
        data = json.loads(candidate.read_text(encoding="utf-8"))
        return data.get("text_config", data) if isinstance(data, dict) else None
    except Exception:
        return None


def _num_experts(model_cfg: dict[str, Any]) -> int:
    for key in ("num_local_experts", "num_experts", "n_routed_experts"):
        val = model_cfg.get(key)
        if isinstance(val, int) and val > 0:
            return val
    return 0


def _validate_fault_injection(
    fault_cfg: dict[str, Any],
    errors: list[dict[str, str]],
    warnings: list[str],
    *,
    ns3_links: list[dict[str, Any]] | None,
    base_path: str = "/ns3/fault_injection",
) -> None:
    if not isinstance(fault_cfg, dict):
        errors.append({"path": base_path, "msg": "fault_injection must be an object"})
        return
    enabled = fault_cfg.get("enabled", True)
    if not enabled:
        if isinstance(fault_cfg.get("faults"), list) and len(fault_cfg["faults"]) > 0:
            warnings.append(
                f"已配置 {len(fault_cfg['faults'])} 条故障规则，但全局开关 enabled=false，本次运行不会实际注入故障"
            )
        return

    on_partition = fault_cfg.get("on_partition", "warn")
    if on_partition not in ("warn", "error"):
        errors.append({
            "path": f"{base_path}/on_partition",
            "msg": f"on_partition must be 'warn' or 'error', got {on_partition!r}",
        })

    rules = fault_cfg.get("faults", [])
    if not isinstance(rules, list):
        errors.append({"path": f"{base_path}/faults", "msg": "faults must be a list"})
        return

    # Build undirected edge set from ns3.links for existence & partition checks
    configured_edges: set[tuple[int, int]] = set()
    if isinstance(ns3_links, list):
        for lk in ns3_links:
            if isinstance(lk, dict) and "src" in lk and "dst" in lk:
                s, d = int(lk["src"]), int(lk["dst"])
                configured_edges.add((min(s, d), max(s, d)))

    # Compute IB RTO total budget in ns: 4096 ns * 2^ib_timeout * ib_retry_cnt
    rto_cfg = fault_cfg.get("rto") if isinstance(fault_cfg.get("rto"), dict) else {}
    rto_enabled = rto_cfg.get("enabled", True)
    ib_timeout = int(rto_cfg.get("ib_timeout", 20))
    ib_retry_cnt = int(rto_cfg.get("ib_retry_cnt", 7))
    rto_budget_ns = (4096 * (1 << ib_timeout) * ib_retry_cnt) if (rto_enabled and ib_retry_cnt > 0) else 0

    # Track (directed_edge, axis) -> list of (start_ns, end_ns, rule_idx) for overlap detection
    intervals: dict[tuple[tuple[int, int], str], list[tuple[int, int, int]]] = {}

    for idx, rule in enumerate(rules):
        rpath = f"{base_path}/faults/{idx}"
        if not isinstance(rule, dict):
            errors.append({"path": rpath, "msg": "fault rule must be an object"})
            continue
        if rule.get("enabled") is False:
            continue

        target = rule.get("target")
        effect = rule.get("effect")
        schedule = rule.get("schedule")
        if not isinstance(target, dict):
            errors.append({"path": f"{rpath}/target", "msg": "target is required"})
            continue
        if not isinstance(effect, dict):
            errors.append({"path": f"{rpath}/effect", "msg": "effect is required"})
            continue
        if not isinstance(schedule, dict):
            errors.append({"path": f"{rpath}/schedule", "msg": "schedule is required"})
            continue

        kind = effect.get("type")
        if kind not in _VALID_FAULT_EFFECTS:
            errors.append({
                "path": f"{rpath}/effect/type",
                "msg": f"effect.type must be one of {sorted(_VALID_FAULT_EFFECTS)}, got {kind!r}",
            })
            continue
        direction = target.get("direction", "both")
        if direction not in ("both", "forward"):
            errors.append({
                "path": f"{rpath}/target/direction",
                "msg": f"direction must be 'both' or 'forward', got {direction!r}",
            })
        if kind == "down":
            mode = effect.get("mode", "hard")
            if mode not in _VALID_DOWN_MODES:
                errors.append({
                    "path": f"{rpath}/effect/mode",
                    "msg": f"down effect mode must be 'hard' or 'blackhole', got {mode!r}",
                })
            elif mode == "hard" and direction == "forward":
                errors.append({
                    "path": f"{rpath}/target/direction",
                    "msg": "down(mode='hard') 不支持单向 forward，请改用 direction='both' 或 mode='blackhole'",
                })
        elif kind == "bandwidth":
            bw = effect.get("bandwidth_gbps")
            sc = effect.get("scale")
            if (bw is None) == (sc is None) or (bw is not None and float(bw) <= 0) or (sc is not None and float(sc) <= 0):
                errors.append({
                    "path": f"{rpath}/effect",
                    "msg": "bandwidth 故障必须指定正数的 bandwidth_gbps（或 scale）",
                })
        elif kind == "loss":
            er = effect.get("error_rate")
            if er is None or not (0 < float(er) <= 1.0):
                errors.append({
                    "path": f"{rpath}/effect/error_rate",
                    "msg": "loss 故障的 error_rate 必须在 (0, 1] 之间",
                })
        elif kind == "delay":
            dn = effect.get("delay_ns")
            sc = effect.get("scale")
            if (dn is None) == (sc is None) or (dn is not None and float(dn) < 0):
                errors.append({
                    "path": f"{rpath}/effect",
                    "msg": "delay 故障必须指定非负的 delay_ns（或 scale）",
                })

        # Resolve directed edges for existence & conflict detection
        edges: list[tuple[int, int]] = []
        raw_pairs: list[list[int]] = []
        if "link" in target and isinstance(target["link"], list) and len(target["link"]) == 2:
            raw_pairs = [target["link"]]
        elif "links" in target and isinstance(target["links"], list):
            raw_pairs = [p for p in target["links"] if isinstance(p, list) and len(p) == 2]
        if not raw_pairs:
            errors.append({"path": f"{rpath}/target", "msg": "必须指定目标链路 target.link [src, dst]"})
            continue
        for pair in raw_pairs:
            s, d = int(pair[0]), int(pair[1])
            if s == d:
                errors.append({"path": f"{rpath}/target/link", "msg": f"目标链路不能是自环 [{s}, {d}]"})
                continue
            if configured_edges and (min(s, d), max(s, d)) not in configured_edges:
                errors.append({
                    "path": f"{rpath}/target/link",
                    "msg": f"目标链路 [{s}, {d}] 不在当前 ns3.links 拓扑中，请重新选链",
                })
            edges.append((s, d))
            if direction == "both":
                edges.append((d, s))

        # Schedule window check
        smode = schedule.get("mode", "window")
        if smode not in ("window", "periodic"):
            errors.append({
                "path": f"{rpath}/schedule/mode",
                "msg": f"schedule.mode must be 'window' or 'periodic', got {smode!r}",
            })
            continue
        if smode == "window":
            start_ns = schedule.get("start_ns", 0)
            end_ns = schedule.get("end_ns")
            if end_ns is None and schedule.get("duration_ns") is not None:
                end_ns = start_ns + schedule["duration_ns"]
            if end_ns is not None and end_ns <= start_ns:
                errors.append({
                    "path": f"{rpath}/schedule",
                    "msg": f"结束时间 ({end_ns} ns) 必须大于开始时间 ({start_ns} ns)",
                })
                continue
            # Pre-flight check: unrecoverable down/blackhole or outage exceeding IB RTO
            if kind == "down":
                if end_ns is None:
                    errors.append({
                        "path": f"{rpath}/schedule",
                        "msg": "断链/黑洞故障未设置结束时间，会导致仿真超时失败或永久卡死",
                    })
                elif rto_budget_ns > 0 and (end_ns - start_ns) > rto_budget_ns:
                    errors.append({
                        "path": f"{rpath}/schedule",
                        "msg": (
                            f"断链持续时间 ({(end_ns - start_ns)/1e6:.2f} ms) 超过 IB RTO 重传总预算 "
                            f"({rto_budget_ns/1e6:.2f} ms)，仿真运行中会触发 'RDMA retry count exceeded' 报错；"
                            "请缩短故障窗口或增大 rto.ib_timeout / rto.ib_retry_cnt"
                        ),
                    })
                elif not rto_enabled:
                    errors.append({
                        "path": f"{base_path}/rto",
                        "msg": "存在断链/黑洞故障但已关闭 RTO，仿真可能因无法重传而挂死",
                    })
            axis = f"down:{effect.get('mode', 'hard')}" if kind == "down" else kind
            eff_end = end_ns if end_ns is not None else 10**18
            for edge in edges:
                key = (edge, axis)
                for prev_s, prev_e, prev_idx in intervals.get(key, []):
                    if start_ns < prev_e and prev_s < eff_end:
                        errors.append({
                            "path": f"{rpath}/schedule",
                            "msg": (
                                f"故障规则 #{idx} 与规则 #{prev_idx} 在有向链路 "
                                f"{edge[0]}->{edge[1]}（类型 '{axis}'）上时间重叠"
                            ),
                        })
                intervals.setdefault(key, []).append((start_ns, eff_end, idx))


def _check_fault_partition(
    fault_cfg: dict[str, Any],
    ns3_links: list[dict[str, Any]] | None,
    total_npus: int,
    errors: list[dict[str, str]],
    warnings: list[str],
    base_path: str = "/ns3/fault_injection",
) -> None:
    """Check whether any down/blackhole/100%-loss fault completely disconnects NPU endpoints."""
    if not isinstance(ns3_links, list) or not ns3_links or total_npus <= 1:
        return
    if not fault_cfg.get("enabled", True):
        return

    on_partition = fault_cfg.get("on_partition", "error")
    allow_fallback = bool(fault_cfg.get("allow_cross_tier_fallback", False))

    # Build initial adjacency (overall and per-tier)
    all_edges: list[tuple[int, int, str]] = []
    for lk in ns3_links:
        if isinstance(lk, dict) and "src" in lk and "dst" in lk:
            s, d = int(lk["src"]), int(lk["dst"])
            cls = str(lk.get("link_class") or "default").lower()
            all_edges.append((min(s, d), max(s, d), cls))

    def _reachable_pairs(edges_subset: list[tuple[int, int, str]]) -> set[tuple[int, int]]:
        adj: dict[int, list[int]] = {}
        for u, v, _ in edges_subset:
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)
        pairs: set[tuple[int, int]] = set()
        for src in range(total_npus):
            seen = {src}
            stack = [src]
            while stack:
                cur = stack.pop()
                for nb in adj.get(cur, ()):
                    if nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
            for dst in seen:
                if dst > src and dst < total_npus:
                    pairs.add((src, dst))
        return pairs

    # Collect blocking (disconnecting) intervals per edge
    events: list[tuple[int, int, tuple[int, int], str]] = []
    for idx, rule in enumerate(fault_cfg.get("faults") or []):
        if not isinstance(rule, dict) or rule.get("enabled") is False:
            continue
        eff = rule.get("effect") or {}
        etype = eff.get("type")
        blocks_traffic = (
            etype == "down"
            or (etype == "loss" and float(eff.get("error_rate") or 0) >= 1.0)
        )
        if not blocks_traffic:
            continue
        sched = rule.get("schedule") or {}
        if sched.get("mode", "window") != "window":
            continue
        start_ns = int(sched.get("start_ns", 0))
        end_ns = sched.get("end_ns")
        if end_ns is None and sched.get("duration_ns") is not None:
            end_ns = start_ns + int(sched["duration_ns"])
        tgt = rule.get("target") or {}
        raw_pairs = [tgt["link"]] if isinstance(tgt.get("link"), list) and len(tgt["link"]) == 2 else (tgt.get("links") or [])
        rid = str(rule.get("id") or f"fault_{idx}")
        for p in raw_pairs:
            if isinstance(p, list) and len(p) == 2:
                e = (min(int(p[0]), int(p[1])), max(int(p[0]), int(p[1])))
                events.append((start_ns, 1, e, rid))
                if end_ns is not None:
                    events.append((int(end_ns), 0, e, rid))

    if not events:
        return

    # Baseline reachability (overall or per link_class tier)
    if allow_fallback:
        base_reach = {"all": _reachable_pairs(all_edges)}
    else:
        classes = {c for _, _, c in all_edges}
        base_reach = {
            c: _reachable_pairs([x for x in all_edges if x[2] == c])
            for c in classes
        }

    events.sort(key=lambda x: (x[0], x[1]))
    down_counts: dict[tuple[int, int], int] = {}
    for _, action, edge, rid in events:
        if action == 1:
            down_counts[edge] = down_counts.get(edge, 0) + 1
        else:
            down_counts[edge] = max(0, down_counts.get(edge, 0) - 1)
        if action != 1:
            continue
        remaining = [x for x in all_edges if down_counts.get((x[0], x[1]), 0) == 0]
        partitioned_tier = None
        if allow_fallback:
            if not base_reach["all"].issubset(_reachable_pairs(remaining)):
                partitioned_tier = "全局网络"
        else:
            for c, req in base_reach.items():
                if req and not req.issubset(_reachable_pairs([x for x in remaining if x[2] == c])):
                    partitioned_tier = f"{c} 层"
                    break
        if partitioned_tier is not None:
            msg = (
                f"故障规则 '{rid}' 断开链路 [{edge[0]}, {edge[1]}] 后会导致{partitioned_tier}网络分区（端点完全不通），"
                "仿真将无法完成集合通信；若需测试可恢复的临时断链，请将 on_partition 设为 warn 或改选存在冗余路径的链路"
            )
            if on_partition == "error":
                errors.append({"path": f"{base_path}/faults", "msg": msg})
            else:
                warnings.append(msg)
            break


def _structural_validate(
    spec: dict[str, Any],
    repo_root: Path,
) -> tuple[list[dict[str, str]], list[str], dict[str, Any]]:
    """Pure-Python structural & domain-constraint validation."""
    errors: list[dict[str, str]] = []
    warnings: list[str] = []

    cluster = copy.deepcopy(spec.get("cluster") or {})
    cli = spec.get("cli") or {}
    fault = spec.get("fault") or {}
    workload = spec.get("workload") or {}
    backend = cli.get("network_backend", "ns3")
    if backend == "ns3" and isinstance(cluster, dict):
        cluster.pop("collective_links", None)

    if not isinstance(cluster, dict):
        errors.append({"path": "/cluster", "msg": "cluster config must be a JSON object"})
        return errors, warnings, {}

    nodes = cluster.get("nodes")
    if not isinstance(nodes, list) or len(nodes) == 0:
        errors.append({"path": "/nodes", "msg": "cluster must define at least one node"})
        return errors, warnings, cluster

    num_nodes = cluster.get("num_nodes")
    if num_nodes is not None and num_nodes != len(nodes):
        errors.append({
            "path": "/num_nodes",
            "msg": f"num_nodes ({num_nodes}) does not match len(nodes) ({len(nodes)})",
        })

    # Apply hardware defaults if available
    try:
        from serving.core.hardware_defaults import apply_hardware_defaults
        apply_hardware_defaults(cluster, logger=None)
    except Exception:
        pass

    async_sched = cli.get("async_scheduling", True)
    total_npus = 0

    for n_idx, node in enumerate(nodes):
        if not isinstance(node, dict):
            errors.append({"path": f"/nodes/{n_idx}", "msg": "node must be an object"})
            continue
        instances = node.get("instances")
        if not isinstance(instances, list) or len(instances) == 0:
            errors.append({"path": f"/nodes/{n_idx}/instances", "msg": "node must have at least one instance"})
            continue
        for i_idx, inst in enumerate(instances):
            ipath = f"/nodes/{n_idx}/instances/{i_idx}"
            if not isinstance(inst, dict):
                errors.append({"path": ipath, "msg": "instance must be an object"})
                continue
            model_name = inst.get("model_name")
            if not model_name:
                errors.append({"path": f"{ipath}/model_name", "msg": "model_name is required"})
            model_cfg = _load_model_config(repo_root, model_name) if model_name else None
            if model_name and model_cfg is None:
                warnings.append(f"Model config configs/model/{model_name}.json not found")

            tp = inst.get("tp_size")
            pp = inst.get("pp_size", 1)
            ep = inst.get("ep_size")
            num_npus = inst.get("num_npus")
            dp_group = inst.get("dp_group")

            if pp is None:
                pp = 1
            if tp is None and num_npus is not None and pp >= 1 and num_npus % pp == 0:
                tp = num_npus // pp
            elif tp is None:
                tp = 1
            if num_npus is None:
                num_npus = tp * pp
            inst["tp_size"] = tp
            inst["pp_size"] = pp
            inst["num_npus"] = num_npus

            if tp < 1:
                errors.append({"path": f"{ipath}/tp_size", "msg": f"tp_size must be >= 1, got {tp}"})
            if pp < 1:
                errors.append({"path": f"{ipath}/pp_size", "msg": f"pp_size must be >= 1, got {pp}"})
            if num_npus != tp * pp:
                errors.append({
                    "path": f"{ipath}/num_npus",
                    "msg": f"num_npus ({num_npus}) != tp_size ({tp}) * pp_size ({pp})",
                })
            if ep is not None:
                if ep < 1:
                    errors.append({"path": f"{ipath}/ep_size", "msg": f"ep_size must be >= 1, got {ep}"})
                if dp_group is None and ep > tp:
                    errors.append({
                        "path": f"{ipath}/ep_size",
                        "msg": f"ep_size ({ep}) > tp_size ({tp}) requires dp_group to be set",
                    })
            if model_cfg:
                n_layers = model_cfg.get("num_hidden_layers")
                if n_layers is not None and pp > n_layers:
                    errors.append({
                        "path": f"{ipath}/pp_size",
                        "msg": f"pp_size ({pp}) exceeds model num_hidden_layers ({n_layers})",
                    })
                n_exp = _num_experts(model_cfg)
                if n_exp > 0 and ep is not None and ep > 0 and n_exp % ep != 0:
                    errors.append({
                        "path": f"{ipath}/ep_size",
                        "msg": f"num_experts ({n_exp}) is not divisible by ep_size ({ep})",
                    })
            total_npus += num_npus

    # ns-3 validation
    ns3_block = cluster.get("ns3")
    if backend == "ns3" and isinstance(ns3_block, dict):
        ns3_cfg = ns3_block.get("config") or {}
        if isinstance(ns3_cfg, dict) and "CC_MODE" in ns3_cfg:
            cc_mode = ns3_cfg["CC_MODE"]
            if cc_mode not in _VALID_CC_MODES:
                errors.append({
                    "path": "/ns3/config/CC_MODE",
                    "msg": f"CC_MODE must be one of {sorted(_VALID_CC_MODES)}, got {cc_mode!r}",
                })
        host_delay = ns3_block.get("host_dispatch_latency_ns", 0)
        if host_delay and host_delay > 0 and async_sched:
            warnings.append(
                f"ns3.host_dispatch_latency_ns ({host_delay} ns) is set while async_scheduling is enabled; "
                "disable --async-scheduling if you do not want both effects active"
            )
        if ns3_block.get("links") is None and cluster.get("link_bw") is None:
            warnings.append(
                "ns3 default mesh uses link_bw inherited from hardware.yaml; "
                "set link_bw or ns3.links explicitly for packet-level results"
            )

    if cluster.get("collective_links") and backend != "analytical":
        errors.append({
            "path": "/collective_links",
            "msg": "collective_links requires the analytical network backend",
        })

    # Fault injection validation
    effective_fault = None
    if fault.get("mode") == "file" and fault.get("config"):
        effective_fault = fault["config"]
    elif fault.get("mode") == "inline" and fault.get("config"):
        effective_fault = fault["config"]
    elif isinstance(ns3_block, dict) and isinstance(ns3_block.get("fault_injection"), dict):
        effective_fault = ns3_block["fault_injection"]

    if effective_fault is not None:
        if backend != "ns3" and effective_fault.get("enabled", True):
            warnings.append("Fault injection is configured, but analytical backend ignores ns3.fault_injection")
        ns3_links = ns3_block.get("links") if isinstance(ns3_block, dict) else None
        _validate_fault_injection(effective_fault, errors, warnings, ns3_links=ns3_links)
        if backend == "ns3":
            _check_fault_partition(effective_fault, ns3_links, total_npus, errors, warnings)

        # Mutual exclusion between fault_injection.rto and ns3.config.IB_*
        if (
            effective_fault.get("enabled", True)
            and effective_fault.get("rto")
            and isinstance(ns3_block, dict)
            and isinstance(ns3_block.get("config"), dict)
        ):
            for ib_key in ("IB_TIMEOUT", "IB_RETRY_CNT"):
                if ib_key in ns3_block["config"]:
                    errors.append({
                        "path": f"/ns3/config/{ib_key}",
                        "msg": f"{ib_key} cannot be combined with ns3.fault_injection.rto",
                    })

    # Workload check
    dataset = workload.get("dataset") or cli.get("dataset")
    if dataset:
        ds_path = (repo_root / dataset).resolve()
        try:
            ds_path.relative_to(repo_root.resolve())
        except ValueError:
            errors.append({"path": "/workload/dataset", "msg": "dataset path must be inside the repository"})
        else:
            if not ds_path.is_file():
                errors.append({"path": "/workload/dataset", "msg": f"dataset file not found: {dataset}"})

    return errors, warnings, cluster


def expand_pd_ns3_topology(cluster: dict[str, Any]) -> dict[str, Any]:
    """Transparently expand physical-ID ns3 topology for PD-disaggregated clusters.

    In ASTRA-Sim, each ``pd_type == 'prefill'`` instance reserves ``num_npus * 2``
    logical host IDs (primary + paired shadow rank). Users configure physical GPU
    IDs ``0..P-1`` and switches ``P..P+S-1`` in WebUI; when ``ns3.switches`` uses
    physical numbering, this helper shifts switch IDs and attaches the hidden
    shadow ranks to the same switches as their primary prefill GPUs.
    """
    ns3 = cluster.get("ns3")
    if not isinstance(ns3, dict):
        return cluster
    switches = ns3.get("switches")
    links = ns3.get("links")
    if not isinstance(switches, list) or not switches or not isinstance(links, list):
        return cluster

    phys_to_logical: dict[int, int] = {}
    shadow_for_phys: dict[int, int] = {}
    phys_cursor = 0
    log_cursor = 0
    has_prefill = False

    for node in cluster.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        for inst in node.get("instances") or []:
            if not isinstance(inst, dict):
                continue
            tp = int(inst.get("tp_size") or 1)
            pp = int(inst.get("pp_size") or 1)
            n = int(inst.get("num_npus") or (tp * pp))
            if inst.get("pd_type") == "prefill":
                has_prefill = True
                for k in range(n):
                    phys_to_logical[phys_cursor + k] = log_cursor + k
                    shadow_for_phys[phys_cursor + k] = log_cursor + n + k
                phys_cursor += n
                log_cursor += n * 2
            else:
                for k in range(n):
                    phys_to_logical[phys_cursor + k] = log_cursor + k
                phys_cursor += n
                log_cursor += n

    delta = log_cursor - phys_cursor
    if not has_prefill or delta <= 0:
        return cluster

    sw_ints = [int(s) for s in switches]
    if min(sw_ints) != phys_cursor:
        # Already uses logical IDs; leave untouched.
        return cluster

    def _remap(node_id: int) -> int:
        if node_id in phys_to_logical:
            return phys_to_logical[node_id]
        return node_id + delta

    new_switches = [s + delta for s in sw_ints]
    new_links: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    def _add_link(src: int, dst: int, template: dict[str, Any]) -> None:
        key = (min(src, dst), max(src, dst))
        if src == dst or key in seen:
            return
        seen.add(key)
        lk = dict(template)
        lk["src"] = src
        lk["dst"] = dst
        new_links.append(lk)

    for lk in links:
        if not isinstance(lk, dict) or "src" not in lk or "dst" not in lk:
            continue
        s_raw, d_raw = int(lk["src"]), int(lk["dst"])
        s_new, d_new = _remap(s_raw), _remap(d_raw)
        _add_link(s_new, d_new, lk)
        if s_raw in shadow_for_phys:
            _add_link(shadow_for_phys[s_raw], d_new, lk)
        if d_raw in shadow_for_phys:
            _add_link(s_new, shadow_for_phys[d_raw], lk)

    out = copy.deepcopy(cluster)
    out["ns3"]["switches"] = new_switches
    out["ns3"]["links"] = new_links

    # Remap inline fault target links if present
    fi = out["ns3"].get("fault_injection")
    if isinstance(fi, dict) and isinstance(fi.get("faults"), list):
        for rule in fi["faults"]:
            tgt = rule.get("target") if isinstance(rule, dict) else None
            if not isinstance(tgt, dict):
                continue
            if isinstance(tgt.get("link"), list) and len(tgt["link"]) == 2:
                tgt["link"] = [_remap(int(tgt["link"][0])), _remap(int(tgt["link"][1]))]
            if isinstance(tgt.get("links"), list):
                tgt["links"] = [
                    [_remap(int(p[0])), _remap(int(p[1]))]
                    for p in tgt["links"]
                    if isinstance(p, list) and len(p) == 2
                ]
    return out


def validate_spec(spec: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    """Validate a RunSpec and return ``{ok, errors, warnings, resolved, mode}``."""
    repo_root = Path(repo_root).resolve()
    errors, warnings, resolved = _structural_validate(spec, repo_root)
    mode = "structural"

    # When running inside the simulator environment (rich + yaml + pandas available),
    # also run the authoritative serving.core validators without launching ASTRA-Sim.
    if not errors:
        try:
            from serving.core.config_builder import build_cluster_config
            from serving.core.ns3_config import prepare_ns3_inputs
            from serving.core.run_paths import build_run_paths

            mode = "authoritative"
            cluster_copy = copy.deepcopy(spec.get("cluster") or {})
            fault = spec.get("fault") or {}
            if fault.get("mode") in ("inline", "file") and fault.get("config"):
                cluster_copy.setdefault("ns3", {})["fault_injection"] = fault["config"]

            cli = spec.get("cli") or {}
            backend = cli.get("network_backend", "ns3")
            if backend == "ns3":
                cluster_copy.pop("collective_links", None)
                cluster_copy = expand_pd_ns3_topology(cluster_copy)
            astra_sim = str(repo_root / "astra-sim")

            with tempfile.TemporaryDirectory(prefix="webui_validate_") as tmpdir:
                cfg_file = Path(tmpdir) / "cluster.json"
                cfg_file.write_text(json.dumps(cluster_copy, indent=2), encoding="utf-8")
                inputs_root = os.path.join(tmpdir, "inputs")
                run_paths = build_run_paths(astra_sim, "validate", inputs_root=inputs_root)
                prev_cwd = os.getcwd()
                try:
                    os.chdir(astra_sim)
                    built = build_cluster_config(
                        astra_sim,
                        str(cfg_file),
                        bool(cli.get("enable_local_offloading", False)),
                        bool(cli.get("enable_attn_offloading", False)),
                        inputs_root=run_paths.inputs_root,
                        network_backend=backend,
                    )
                    if backend == "ns3":
                        prepare_ns3_inputs(
                            astra_sim,
                            run_paths,
                            built,
                            cluster_copy.get("ns3"),
                            base_dirs=(tmpdir, str(repo_root)),
                        )
                finally:
                    os.chdir(prev_cwd)
        except ModuleNotFoundError:
            warnings.append(
                "Running outside the simulator container: structural checks passed, "
                "but full ASTRA-Sim/ns-3 validation requires the simulator environment."
            )
        except Exception as exc:
            err_path = getattr(exc, "path", "/cluster")
            errors.append({"path": str(err_path), "msg": str(exc)})

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "resolved": resolved,
        "mode": mode,
    }
