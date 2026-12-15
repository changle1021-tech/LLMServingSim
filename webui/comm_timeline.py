"""Build time-series communication & topology playback payloads for ns-3 runs.

Combines:
- Topology & GPU-to-node / parallelism metadata (``cluster.json``, ``network_manifest.json``, ``topology.txt``)
- Per-port link traffic time series (``ns3/output/port_bandwidth.csv``)
- End-to-end flow events (``ns3/output/fct.txt``)
- Hop-by-hop routing table (``ns3/output/routes.txt``)
- Executed link fault events (``ns3/output/faults.csv``)
"""

from __future__ import annotations

from collections import OrderedDict
import csv
import json
import math
from pathlib import Path
from typing import Any


_CACHE_MAX = 12
_TIMELINE_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()


def _ip_hex_to_node_id(raw: str) -> int:
    """Decode ns-3 RDMA hex IP (e.g. '0b000201' -> node 2)."""
    return (int(raw, 16) >> 8) & 0xFFFF


def _parse_bw_bps(token: str) -> float:
    s = token.strip().lower()
    if s.endswith("gbps"):
        return float(s[:-4]) * 1e9
    if s.endswith("mbps"):
        return float(s[:-4]) * 1e6
    if s.endswith("kbps"):
        return float(s[:-4]) * 1e3
    if s.endswith("bps"):
        return float(s[:-3])
    return float(s)


def _parse_latency_ns(token: str) -> float:
    s = token.strip().lower()
    if s.endswith("ns"):
        return float(s[:-2])
    if s.endswith("us"):
        return float(s[:-2]) * 1e3
    if s.endswith("ms"):
        return float(s[:-2]) * 1e6
    if s.endswith("s"):
        return float(s[:-1]) * 1e9
    return float(s)


def _load_topology_and_roles(
    run_dir: Path,
    ns3_dir: Path,
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Load cluster node groupings, GPU parallelism roles, switches, and links."""
    cluster: dict[str, Any] = {}
    cluster_path = run_dir / "cluster.json"
    if cluster_path.is_file():
        try:
            cluster = json.loads(cluster_path.read_text(encoding="utf-8"))
        except Exception:
            cluster = {}

    manifest: dict[str, Any] = {}
    manifest_path = ns3_dir / "network_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    # Build GPU ownership & parallelism metadata from cluster.json
    # Note: In ASTRA-Sim, each pd_type == "prefill" instance allocates 2 * num_npus
    # logical host IDs (primary ranks + paired shadow KV-sender ranks).
    raw_node_groups: list[dict[str, Any]] = []
    gpu_meta: dict[int, dict[str, Any]] = {}
    gpu_cursor = 0
    inst_global_idx = 0
    for ni, node in enumerate(cluster.get("nodes") or []):
        gpus: list[int] = []
        for inst in node.get("instances") or []:
            tp = max(1, int(inst.get("tp_size") or 1))
            pp = max(1, int(inst.get("pp_size") or 1))
            ep = max(1, int(inst.get("ep_size") or 1))
            cnt = max(1, int(inst.get("num_npus") or (tp * pp)))
            pd_type = inst.get("pd_type")
            primary_start = gpu_cursor
            for local_rank in range(cnt):
                gid = gpu_cursor
                gpu_cursor += 1
                gpus.append(gid)
                gpu_meta[gid] = {
                    "id": gid,
                    "node_idx": ni,
                    "instance_idx": inst_global_idx,
                    "tp_size": tp,
                    "pp_size": pp,
                    "ep_size": ep,
                    "tp_rank": local_rank % tp,
                    "pp_rank": (local_rank // tp) % pp,
                    "pd_type": pd_type,
                    "is_shadow": False,
                }
            if pd_type == "prefill":
                for local_rank in range(cnt):
                    gid = gpu_cursor
                    gpu_cursor += 1
                    gpus.append(gid)
                    gpu_meta[gid] = {
                        "id": gid,
                        "node_idx": ni,
                        "instance_idx": inst_global_idx,
                        "tp_size": tp,
                        "pp_size": pp,
                        "ep_size": ep,
                        "tp_rank": local_rank % tp,
                        "pp_rank": (local_rank // tp) % pp,
                        "pd_type": "prefill_shadow",
                        "is_shadow": True,
                        "primary_gpu": primary_start + local_rank,
                    }
            inst_global_idx += 1
        raw_node_groups.append({"node_idx": ni, "gpus": gpus})

    # Switches & links: prefer network_manifest.json, fallback to topology.txt, then cluster.json
    switches: list[int] = []
    links: list[dict[str, Any]] = []
    if manifest.get("links"):
        switches = [int(x) for x in (manifest.get("switches") or [])]
        for lk in manifest.get("links") or []:
            bw_bps = float(lk.get("bandwidth_bps") or 0.0)
            links.append({
                "src": int(lk["src"]),
                "dst": int(lk["dst"]),
                "bandwidth_gbps": round(bw_bps / 1e9, 3),
                "latency_ns": float(lk.get("latency_ns") or 0.0),
                "link_class": str(lk.get("link_class") or ""),
            })
    elif (ns3_dir / "topology.txt").is_file():
        lines = [
            ln.strip()
            for ln in (ns3_dir / "topology.txt").read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.strip()
        ]
        if len(lines) >= 2:
            switches = [int(x) for x in lines[1].split()]
            for ln in lines[2:]:
                parts = ln.split()
                if len(parts) < 4:
                    continue
                bw_bps = _parse_bw_bps(parts[2])
                lat_ns = _parse_latency_ns(parts[3])
                lcls = parts[5] if len(parts) >= 6 else ""
                links.append({
                    "src": int(parts[0]),
                    "dst": int(parts[1]),
                    "bandwidth_gbps": round(bw_bps / 1e9, 3),
                    "latency_ns": lat_ns,
                    "link_class": lcls,
                })
    else:
        ns3_cfg = cluster.get("ns3") or {}
        switches = [int(x) for x in (ns3_cfg.get("switches") or [])]
        for lk in ns3_cfg.get("links") or []:
            links.append({
                "src": int(lk["src"]),
                "dst": int(lk["dst"]),
                "bandwidth_gbps": float(lk.get("bandwidth_gbps") or 0.0),
                "latency_ns": float(lk.get("latency_ns") or 0.0),
                "link_class": str(lk.get("link_class") or ""),
            })

    # Group GPUs into physical host boxes aligned with their NVSwitch domains so
    # each NVSwitch sits cleanly under its own host with zero cross-box NVLink lines.
    switch_set = set(switches)
    gpu_to_nvsw: dict[int, int] = {}
    for lk in links:
        if lk.get("link_class") == "nvlink":
            s, d = int(lk["src"]), int(lk["dst"])
            if s not in switch_set and d in switch_set:
                gpu_to_nvsw[s] = d
            elif d not in switch_set and s in switch_set:
                gpu_to_nvsw[d] = s

    node_groups: list[dict[str, Any]] = []
    host_idx = 0
    for grp in raw_node_groups:
        ni = grp["node_idx"]
        gpus = grp["gpus"]
        by_nvsw: dict[int, list[int]] = {}
        ungrouped: list[int] = []
        for g in gpus:
            sw = gpu_to_nvsw.get(g)
            if sw is not None:
                by_nvsw.setdefault(sw, []).append(g)
            else:
                ungrouped.append(g)
        if len(by_nvsw) > 1:
            for sw in sorted(by_nvsw.keys()):
                node_groups.append({
                    "node_idx": host_idx,
                    "label": f"主机 {host_idx}（逻辑节点 {ni}）",
                    "gpus": by_nvsw[sw],
                })
                host_idx += 1
            if ungrouped:
                node_groups.append({
                    "node_idx": host_idx,
                    "label": f"主机 {host_idx}（逻辑节点 {ni}）",
                    "gpus": ungrouped,
                })
                host_idx += 1
        else:
            node_groups.append({
                "node_idx": ni,
                "label": f"节点 {ni}",
                "gpus": gpus,
            })
            host_idx += 1

    # If cluster.json had no nodes, infer GPUs from manifest npu_endpoints or non-switch endpoints
    if gpu_cursor == 0:
        n_npus = int(manifest.get("npu_endpoints") or 0)
        if n_npus == 0:
            endpoints = sorted({
                ep for lk in links for ep in (lk["src"], lk["dst"]) if ep not in switch_set
            })
            n_npus = (max(endpoints) + 1) if endpoints else 0
        gpus = list(range(n_npus))
        for gid in gpus:
            gpu_meta[gid] = {
                "id": gid,
                "node_idx": 0,
                "instance_idx": 0,
                "tp_size": max(1, n_npus),
                "pp_size": 1,
                "ep_size": 1,
                "tp_rank": gid,
                "pp_rank": 0,
            }
        if gpus:
            node_groups = [{"node_idx": 0, "gpus": gpus}]

    topology = {
        "nodes": node_groups,
        "gpus": [gpu_meta[g] for g in sorted(gpu_meta)],
        "switches": switches,
        "links": links,
        "logical_dims": manifest.get("logical_dims") or [],
        "cc_algorithm": manifest.get("cc_algorithm") or "",
        "pxn": manifest.get("pxn") or "off",
    }
    return topology, gpu_meta


def _classify_comm_type(
    src: int,
    dst: int,
    tier: str,
    gpu_meta: dict[int, dict[str, Any]],
) -> str:
    """Infer high-level LLM parallelism communication domain for a (src, dst) GPU pair."""
    ms = gpu_meta.get(src)
    md = gpu_meta.get(dst)
    if ms and md:
        if ms["instance_idx"] == md["instance_idx"]:
            if ms["pp_rank"] != md["pp_rank"]:
                return "PP"
            return "TP"
        if ms["node_idx"] == md["node_idx"]:
            return "Intra-Node DP/EP"
        return "DP / EP"
    if tier == "nvlink":
        return "TP (NVLink)"
    if tier == "supernode":
        return "Supernode"
    return "RDMA"


def _parse_routes(routes_path: Path) -> tuple[dict[tuple[int, int], str], dict[tuple[int, int], list[list[int]]]]:
    """Parse ``routes.txt`` into host-pair tier and hop-by-hop switch paths."""
    host_tier: dict[tuple[int, int], str] = {}
    host_first_hops: dict[tuple[int, int], list[int]] = {}
    # switch_next[(sw_id, tier, dst)] = [next_hop_ids]
    switch_next: dict[tuple[int, str, int], list[int]] = {}

    if not routes_path.is_file():
        return host_tier, {}

    try:
        lines = routes_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return host_tier, {}

    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "switch" and len(parts) >= 7:
            try:
                sw = int(parts[1])
                tier = parts[2]
                dst = int(parts[4])
                nh_raw = parts[6]
                if nh_raw not in ("-", "none"):
                    switch_next[(sw, tier, dst)] = [int(x) for x in nh_raw.split(",") if x.isdigit()]
            except ValueError:
                continue
        elif len(parts) >= 4:
            try:
                src = int(parts[0])
                dst = int(parts[1])
                tier = parts[2]
                nh_raw = parts[3]
                host_tier[(src, dst)] = tier
                if nh_raw not in ("-", "none"):
                    host_first_hops[(src, dst)] = [int(x) for x in nh_raw.split(",") if x.isdigit()]
            except ValueError:
                continue

    # Expand up to 4 ECMP paths per (src, dst) with cycle protection
    paths: dict[tuple[int, int], list[list[int]]] = {}
    for (src, dst), first_hops in host_first_hops.items():
        tier = host_tier.get((src, dst), "")
        found: list[list[int]] = []

        def _dfs(curr: int, path: list[int]) -> None:
            if len(found) >= 4 or len(path) > 10:
                return
            if curr == dst:
                found.append(list(path))
                return
            nexts = switch_next.get((curr, tier, dst), [])
            for nxt in nexts:
                if nxt in path:
                    continue
                path.append(nxt)
                _dfs(nxt, path)
                path.pop()

        for fh in first_hops:
            if fh == dst:
                found.append([src, dst])
            else:
                _dfs(fh, [src, fh])
        if found:
            paths[(src, dst)] = found

    return host_tier, paths


def _parse_fault_events(faults_csv: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    if not faults_csv.is_file():
        return events
    try:
        with faults_csv.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                try:
                    events.append({
                        "time_ns": int(float(row["time_ns"])),
                        "fault_id": str(row.get("fault_id") or ""),
                        "action": str(row.get("action") or ""),
                        "kind": str(row.get("kind") or ""),
                        "direction": str(row.get("direction") or "both"),
                        "src": int(row["src"]),
                        "dst": int(row["dst"]),
                        "param1": str(row.get("param1") or ""),
                        "param2": str(row.get("param2") or ""),
                    })
                except (KeyError, ValueError, TypeError):
                    continue
    except OSError:
        return []
    events.sort(key=lambda e: e["time_ns"])
    return events


def _file_sig(path: Path) -> tuple[int, int]:
    if not path.is_file():
        return (0, 0)
    st = path.stat()
    return (st.st_size, int(st.st_mtime_ns))


def build_comm_timeline(
    run_dir: Path,
    ns3_dir: Path,
    *,
    bins: int = 240,
    start_ns: int | None = None,
    end_ns: int | None = None,
) -> dict[str, Any]:
    """Build time-binned link utilization and communication flow timeline for a run."""
    bins = max(20, min(600, int(bins)))
    out_dir = ns3_dir / "output"
    port_bw_path = out_dir / "port_bandwidth.csv"
    fct_path = out_dir / "fct.txt"
    routes_path = out_dir / "routes.txt"
    faults_path = out_dir / "faults.csv"

    if not out_dir.is_dir() or (not port_bw_path.is_file() and not fct_path.is_file()):
        return {
            "available": False,
            "reason": "未找到 ns-3 通信监控数据（port_bandwidth.csv 或 fct.txt）。请确认仿真开启了 --keep-inputs 和 ENABLE_NETWORK_MONITOR。",
        }

    cache_key = (
        str(run_dir.resolve()),
        str(ns3_dir.resolve()),
        bins,
        start_ns,
        end_ns,
        _file_sig(port_bw_path),
        _file_sig(fct_path),
        _file_sig(faults_path),
    )
    cached = _TIMELINE_CACHE.get(cache_key)
    if cached is not None:
        _TIMELINE_CACHE.move_to_end(cache_key)
        return cached

    topology, gpu_meta = _load_topology_and_roles(run_dir, ns3_dir)
    host_tier, route_paths = _parse_routes(routes_path)
    fault_events = _parse_fault_events(faults_path)

    # Index physical links: (u, v) -> (link_idx, is_forward)
    dir_link_map: dict[tuple[int, int], tuple[int, bool]] = {}
    link_cap_gbps: list[float] = []
    for idx, lk in enumerate(topology["links"]):
        s, d = int(lk["src"]), int(lk["dst"])
        dir_link_map[(s, d)] = (idx, True)
        dir_link_map[(d, s)] = (idx, False)
        link_cap_gbps.append(max(0.001, float(lk.get("bandwidth_gbps") or 0.0)))
    num_links = len(topology["links"])

    # Pass 1: discover full time range from port_bandwidth.csv (fast scan) or fct.txt
    full_min_ns: int | None = None
    full_max_ns: int | None = None
    bw_interval_ns = 1_000_000

    # Store compact port_bandwidth rows in memory when scanning once
    # Each entry: (time_ns, link_idx, is_fwd, interval_ns, tx_bytes, tx_gbps)
    bw_rows: list[tuple[int, int, bool, int, int, float]] = []
    if port_bw_path.is_file():
        with port_bw_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                try:
                    t = int(row["time_ns"])
                    u = int(row["node_id"])
                    v = int(row["peer_node_id"])
                    itv = int(row["interval_ns"])
                    tx_b = int(row["tx_bytes"])
                    tx_g = float(row["tx_gbps"])
                except (KeyError, ValueError):
                    continue
                t_start_row = max(0, t - itv) if itv > 0 else t
                if full_min_ns is None or t_start_row < full_min_ns:
                    full_min_ns = t_start_row
                if full_max_ns is None or t > full_max_ns:
                    full_max_ns = t
                if itv > 0:
                    bw_interval_ns = itv
                mapping = dir_link_map.get((u, v))
                if mapping is not None and (tx_b > 0 or tx_g > 0.0):
                    bw_rows.append((t, mapping[0], mapping[1], itv, tx_b, tx_g))

    # If port_bandwidth didn't exist or had no range, scan fct.txt for bounds
    if full_min_ns is None or full_max_ns is None or full_max_ns <= full_min_ns:
        if fct_path.is_file():
            with fct_path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) < 8:
                        continue
                    try:
                        t0 = int(parts[5])
                        fct = int(parts[6])
                    except ValueError:
                        continue
                    t1 = t0 + fct
                    if full_min_ns is None or t0 < full_min_ns:
                        full_min_ns = t0
                    if full_max_ns is None or t1 > full_max_ns:
                        full_max_ns = t1

    if full_min_ns is None or full_max_ns is None:
        return {
            "available": False,
            "reason": "ns-3 监控文件为空，无通信事件记录。",
        }

    # Include fault event timestamps in full range
    for fe in fault_events:
        if fe["time_ns"] < full_min_ns:
            full_min_ns = fe["time_ns"]
        if fe["time_ns"] > full_max_ns:
            full_max_ns = fe["time_ns"]

    if full_max_ns <= full_min_ns:
        full_max_ns = full_min_ns + 1_000_000

    win_start = full_min_ns if start_ns is None else max(full_min_ns, int(start_ns))
    win_end = full_max_ns if end_ns is None else min(full_max_ns, int(end_ns))
    if win_end <= win_start:
        win_start, win_end = full_min_ns, full_max_ns

    span_ns = win_end - win_start
    bin_ns = max(1, int(math.ceil(span_ns / bins)))
    actual_bins = max(1, int(math.ceil(span_ns / bin_ns)))

    # Aggregate port_bandwidth into bins:
    # per bin: dict[link_idx, [fwd_bytes, rev_bytes, fwd_gbps_sum, fwd_cnt, rev_gbps_sum, rev_cnt]]
    bin_links: list[dict[int, list[float]]] = [{} for _ in range(actual_bins)]
    for t, lidx, is_fwd, itv, tx_b, tx_g in bw_rows:
        # Sample covers [t - itv, t]
        s0 = t - (itv if itv > 0 else bw_interval_ns)
        s1 = t
        if s1 < win_start or s0 > win_end:
            continue
        b0 = max(0, (max(s0, win_start) - win_start) // bin_ns)
        b1 = min(actual_bins - 1, max(0, (min(s1, win_end) - win_start - 1) // bin_ns))
        # Split bytes proportionally if one sample covers multiple zoomed bins
        n_spanned = max(1, b1 - b0 + 1)
        share_b = tx_b / n_spanned
        for b in range(b0, b1 + 1):
            acc = bin_links[b].get(lidx)
            if acc is None:
                acc = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                bin_links[b][lidx] = acc
            if is_fwd:
                acc[0] += share_b
                acc[2] += tx_g
                acc[3] += 1.0
            else:
                acc[1] += share_b
                acc[4] += tx_g
                acc[5] += 1.0

    # Aggregate fct.txt flows into bins:
    # per bin: dict[(src, dst), [count, bytes, fct_sum, max_slowdown]]
    bin_flows: list[dict[tuple[int, int], list[float]]] = [{} for _ in range(actual_bins)]
    total_flows = 0
    total_flow_bytes = 0
    comm_type_totals: dict[str, dict[str, int]] = {}
    tier_totals: dict[str, dict[str, int]] = {}
    # Cache (src, dst) -> (tier, comm_type)
    pair_meta: dict[tuple[int, int], tuple[str, str]] = {}

    if fct_path.is_file():
        with fct_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 8:
                    continue
                try:
                    src = _ip_hex_to_node_id(parts[0])
                    dst = _ip_hex_to_node_id(parts[1])
                    size_b = int(parts[4])
                    t0 = int(parts[5])
                    fct = int(parts[6])
                    standalone = int(parts[7])
                except ValueError:
                    continue
                t1 = t0 + max(1, fct)
                if t1 < win_start or t0 >= win_end:
                    continue

                total_flows += 1
                total_flow_bytes += size_b

                pair = (src, dst)
                pm = pair_meta.get(pair)
                if pm is None:
                    tier = host_tier.get(pair)
                    if not tier:
                        # Infer tier from node_idx
                        ms = gpu_meta.get(src)
                        md = gpu_meta.get(dst)
                        tier = "nvlink" if (ms and md and ms["node_idx"] == md["node_idx"]) else "rdma"
                    ctype = _classify_comm_type(src, dst, tier, gpu_meta)
                    pm = (tier, ctype)
                    pair_meta[pair] = pm
                tier, ctype = pm

                ct_rec = comm_type_totals.setdefault(ctype, {"flows": 0, "bytes": 0})
                ct_rec["flows"] += 1
                ct_rec["bytes"] += size_b
                tr_rec = tier_totals.setdefault(tier, {"flows": 0, "bytes": 0})
                tr_rec["flows"] += 1
                tr_rec["bytes"] += size_b

                slowdown = (fct / standalone) if standalone > 0 else 1.0
                b0 = max(0, (max(t0, win_start) - win_start) // bin_ns)
                b1 = min(actual_bins - 1, max(0, (min(t1, win_end) - win_start - 1) // bin_ns))
                # Cap spanned bins per single flow to avoid O(N*B) on pathological stalls
                if b1 - b0 > 24:
                    b1 = b0 + 24
                for b in range(b0, b1 + 1):
                    facc = bin_flows[b].get(pair)
                    if facc is None:
                        facc = [0.0, 0.0, 0.0, 0.0]
                        bin_flows[b][pair] = facc
                    facc[0] += 1.0
                    facc[1] += size_b
                    facc[2] += fct
                    if slowdown > facc[3]:
                        facc[3] = slowdown

    # Compute active faults per bin by sweeping fault_events
    active_fault_map: dict[tuple[str, int, int], dict[str, Any]] = {}
    fe_idx = 0
    frames: list[dict[str, Any]] = []
    peak_total_gbps = 0.0
    max_link_gbps = 0.0

    for b in range(actual_bins):
        t_start = win_start + b * bin_ns
        t_end = min(win_end, t_start + bin_ns)
        while fe_idx < len(fault_events) and fault_events[fe_idx]["time_ns"] <= t_end:
            fe = fault_events[fe_idx]
            fkey = (fe["fault_id"], fe["src"], fe["dst"])
            if fe["action"] == "inject":
                active_fault_map[fkey] = fe
            elif fe["action"] == "recover":
                active_fault_map.pop(fkey, None)
            fe_idx += 1

        # Compact link list: [link_idx, fwd_gbps, rev_gbps, fwd_bytes, rev_bytes, util_pct]
        frame_links: list[list[Any]] = []
        total_gbps = 0.0
        for lidx, acc in bin_links[b].items():
            fwd_b, rev_b, fwd_g_sum, fwd_cnt, rev_g_sum, rev_cnt = acc
            # Prefer exact byte-rate over bin duration when bin >= interval, else sample gbps
            if bin_ns >= bw_interval_ns:
                dur_ns = max(1, t_end - t_start)
                fwd_g = (fwd_b * 8.0) / dur_ns
                rev_g = (rev_b * 8.0) / dur_ns
            else:
                fwd_g = (fwd_g_sum / fwd_cnt) if fwd_cnt > 0 else 0.0
                rev_g = (rev_g_sum / rev_cnt) if rev_cnt > 0 else 0.0
            cap = link_cap_gbps[lidx] if lidx < num_links else 1.0
            util = min(100.0, (max(fwd_g, rev_g) / cap) * 100.0)
            total_gbps += fwd_g + rev_g
            if max(fwd_g, rev_g) > max_link_gbps:
                max_link_gbps = max(fwd_g, rev_g)
            frame_links.append([
                lidx,
                round(fwd_g, 2),
                round(rev_g, 2),
                int(round(fwd_b)),
                int(round(rev_b)),
                round(util, 1),
            ])
        frame_links.sort(key=lambda x: x[0])
        if total_gbps > peak_total_gbps:
            peak_total_gbps = total_gbps

        # Compact flows list sorted by bytes desc
        frame_flows: list[dict[str, Any]] = []
        for pair, facc in bin_flows[b].items():
            src, dst = pair
            tier, ctype = pair_meta[pair]
            cnt = int(facc[0])
            frame_flows.append({
                "src": src,
                "dst": dst,
                "comm_type": ctype,
                "tier": tier,
                "count": cnt,
                "bytes": int(facc[1]),
                "avg_fct_ns": int(facc[2] / max(1, cnt)),
                "max_slowdown": round(facc[3], 2),
                "paths": route_paths.get(pair, [[src, dst]]),
            })
        frame_flows.sort(key=lambda x: (-x["bytes"], x["src"], x["dst"]))

        # Active faults in this bin
        frame_faults = [
            {
                "fault_id": fe["fault_id"],
                "kind": fe["kind"],
                "direction": fe["direction"],
                "src": fe["src"],
                "dst": fe["dst"],
                "param1": fe["param1"],
            }
            for fe in active_fault_map.values()
        ]

        frames.append({
            "t_ns": t_start,
            "t_end_ns": t_end,
            "total_gbps": round(total_gbps, 2),
            "links": frame_links,
            "flows": frame_flows,
            "active_faults": frame_faults,
        })

    result = {
        "available": True,
        "full_range_ns": [full_min_ns, full_max_ns],
        "window_range_ns": [win_start, win_end],
        "bin_ns": bin_ns,
        "bw_interval_ns": bw_interval_ns,
        "topology": topology,
        "fault_events": fault_events,
        "summary": {
            "total_flows": total_flows,
            "total_flow_bytes": total_flow_bytes,
            "peak_total_gbps": round(peak_total_gbps, 2),
            "max_link_gbps": round(max_link_gbps, 2),
            "by_comm_type": comm_type_totals,
            "by_tier": tier_totals,
        },
        "frames": frames,
    }

    _TIMELINE_CACHE[cache_key] = result
    while len(_TIMELINE_CACHE) > _CACHE_MAX:
        _TIMELINE_CACHE.popitem(last=False)
    return result
