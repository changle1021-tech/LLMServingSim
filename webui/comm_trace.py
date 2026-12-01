"""Per-collective and per-flow (RDMA QP) communication trace indexing and query engine.

Ingests passive C++ trace outputs (``comm_collectives.csv``, ``comm_messages.csv``,
optional ``comm_subflows.csv``) along with topology, fault logs, and optional
NCCL custom flow-graph metadata into a run-local SQLite cache (``comm_trace.sqlite``)
for sub-millisecond paused inspection and collective-by-collective stepping.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import re
import sqlite3
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .comm_timeline import _load_topology_and_roles, _parse_fault_events


_SCHEMA_VERSION = 1
_BATCH_SIZE = 50_000
_LIVE_REBUILD_COOLDOWN_S = 20.0
_LOG = logging.getLogger(__name__)

_BUILD_LOCKS_GUARD = threading.Lock()
_BUILD_LOCKS: dict[str, threading.Lock] = {}


def _get_build_lock(db_path: Path) -> threading.Lock:
    key = str(db_path.resolve())
    with _BUILD_LOCKS_GUARD:
        lock = _BUILD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _BUILD_LOCKS[key] = lock
        return lock


def _ranks_for_mask(logical_dims: list[int], mask: int, rank: int) -> list[int]:
    """Return sorted global ranks participating with ``rank`` for bitmask ``mask``."""
    if not logical_dims:
        return [rank]
    total = 1
    for d in logical_dims:
        total *= max(1, int(d))
    if rank < 0 or rank >= total:
        return [rank]
    coords: list[int] = []
    rem = rank
    for d in logical_dims:
        d_int = max(1, int(d))
        coords.append(rem % d_int)
        rem //= d_int
    ranks = [0]
    stride = 1
    for dim_idx, d in enumerate(logical_dims):
        d_int = max(1, int(d))
        involved = bool((mask >> dim_idx) & 1) if mask != 0 else False
        if involved:
            ranks = [base + c * stride for c in range(d_int) for base in ranks]
        else:
            ranks = [base + coords[dim_idx] * stride for base in ranks]
        stride *= d_int
    ranks.sort()
    return ranks


def _infer_domain(
    coll_kind: str,
    ranks: list[int],
    gpu_meta: dict[int, dict[str, Any]],
) -> str:
    if coll_kind == "P2P":
        return "PP"
    metas = [gpu_meta[r] for r in ranks if r in gpu_meta]
    if len(metas) < 2:
        return "TP"
    insts = {m["instance_idx"] for m in metas}
    if len(insts) == 1:
        pps = {m["pp_rank"] for m in metas}
        return "PP" if len(pps) > 1 else "TP"
    tps = {m["tp_rank"] for m in metas}
    if len(tps) == 1:
        return "DP / EP"
    return "TP + EP"


_NODE_PREFIX_RE = re.compile(r"^COMM_(?:COLL|SEND|RECV)_NODE_")
_NODE_SUFFIX_RE = re.compile(r"_(?:ALLREDUCE|ALLGATHER|REDUCESCATTER|ALLTOALL|BROADCAST|SEND_\d+_\d+|RECV_\d+_\d+)$")


def _parse_layer_name(et_node_name: str, comm_type: str, coll_kind: str) -> tuple[str, bool]:
    """Return (clean_op_label, starts_new_block)."""
    if coll_kind == "P2P":
        m = re.search(r"_(\d+)_(\d+)$", et_node_name)
        if m:
            return f"PP Send GPU {m.group(1)} → GPU {m.group(2)}", False
        return "PP Point-to-Point", False
    core = _NODE_PREFIX_RE.sub("", et_node_name)
    core = _NODE_SUFFIX_RE.sub("", core)
    low = core.lower()
    if low.startswith("embedding"):
        return "Embedding", False
    if low.startswith("lm_head") or low.startswith("sampler"):
        return "LM Head", False
    if "o_proj" in low:
        return "Attention o_proj", True
    if "qkv" in low or "attn" in low:
        return "Attention", True
    if "expert_start" in low:
        return "MoE Dispatch", False
    if "expert_end_1" in low:
        return "MoE Combine (Gather)", False
    if "expert_end" in low:
        return "MoE Combine", False
    if "down_proj" in low:
        return "FFN down_proj", False
    if core:
        return core, False
    return comm_type, False


def _file_sig(path: Path) -> list[int]:
    try:
        st = path.stat()
    except FileNotFoundError:
        return [0, 0]
    return [st.st_size, int(st.st_mtime_ns)]


def _build_fault_windows(fault_events: list[dict[str, Any]], max_t_ns: int) -> list[dict[str, Any]]:
    open_map: dict[tuple[str, int, int], dict[str, Any]] = {}
    windows: list[dict[str, Any]] = []
    for fe in fault_events:
        k = (fe["fault_id"], fe["src"], fe["dst"])
        if fe["action"] == "inject":
            open_map[k] = fe
        elif fe["action"] == "recover":
            start_ev = open_map.pop(k, None)
            if start_ev is not None:
                windows.append({
                    "fault_id": start_ev["fault_id"],
                    "kind": start_ev["kind"],
                    "direction": start_ev["direction"],
                    "src": start_ev["src"],
                    "dst": start_ev["dst"],
                    "start_ns": start_ev["time_ns"],
                    "end_ns": fe["time_ns"],
                })
    for start_ev in open_map.values():
        windows.append({
            "fault_id": start_ev["fault_id"],
            "kind": start_ev["kind"],
            "direction": start_ev["direction"],
            "src": start_ev["src"],
            "dst": start_ev["dst"],
            "start_ns": start_ev["time_ns"],
            "end_ns": max_t_ns + 1,
        })
    return windows


def _path_edges(path_str: str) -> list[tuple[int, int]]:
    if not path_str:
        return []
    parts = path_str.split(">")
    nodes: list[int] = []
    for p in parts:
        if p.isdigit():
            nodes.append(int(p))
    edges: list[tuple[int, int]] = []
    for i in range(len(nodes) - 1):
        edges.append((nodes[i], nodes[i + 1]))
    return edges


def _check_fault_hit(
    path_start: str,
    path_end: str,
    start_ns: int,
    end_ns: int,
    fault_windows: list[dict[str, Any]],
) -> str:
    if not fault_windows:
        return ""
    edges = set(_path_edges(path_start))
    if path_end and path_end != path_start:
        edges.update(_path_edges(path_end))
    hits: list[str] = []
    for fw in fault_windows:
        if end_ns < fw["start_ns"] or start_ns > fw["end_ns"]:
            continue
        f_src, f_dst = fw["src"], fw["dst"]
        matched = (f_src, f_dst) in edges or (fw["direction"] == "both" and (f_dst, f_src) in edges)
        if matched:
            hits.append(f"{fw['fault_id']}:{fw['kind']}")
    return ";".join(hits)


def _trace_db_path(run_dir: Path) -> Path:
    return run_dir / "comm_trace.sqlite"


def _is_run_active(run_dir: Path) -> bool:
    status_path = run_dir / "status.json"
    if not status_path.is_file():
        return False
    try:
        data = json.loads(status_path.read_text(encoding="utf-8"))
        return data.get("status") == "running"
    except Exception:
        return False


def _db_is_readable(db_path: Path) -> bool:
    if not db_path.is_file():
        return False
    try:
        con = sqlite3.connect(str(db_path), timeout=5.0)
        try:
            row = con.execute("SELECT value FROM meta WHERE key='total_collectives'").fetchone()
            return row is not None
        finally:
            con.close()
    except sqlite3.Error:
        return False


def _db_sig_matches(db_path: Path, sig: str) -> bool:
    if not db_path.is_file():
        return False
    try:
        con = sqlite3.connect(str(db_path), timeout=5.0)
        try:
            row = con.execute("SELECT value FROM meta WHERE key='sig'").fetchone()
            return bool(row and row[0] == sig)
        finally:
            con.close()
    except sqlite3.Error:
        return False


def _live_db_is_fresh(run_dir: Path, db_path: Path) -> bool:
    if not _is_run_active(run_dir) or not db_path.is_file():
        return False
    try:
        age = time.time() - db_path.stat().st_mtime
    except OSError:
        return False
    return age < _LIVE_REBUILD_COOLDOWN_S and _db_is_readable(db_path)


def ensure_comm_trace_db(
    run_dir: Path, ns3_dir: Path, *, background_refresh: bool = False,
) -> tuple[Path | None, str | None]:
    """Open the run cache, optionally serving the current snapshot during refresh."""
    out_dir = ns3_dir / "output"
    coll_csv = out_dir / "comm_collectives.csv"
    msg_csv = out_dir / "comm_messages.csv"
    flow_csv = out_dir / "comm_subflows.csv"
    faults_csv = out_dir / "faults.csv"

    db_path = _trace_db_path(run_dir)
    if not coll_csv.is_file() or not msg_csv.is_file():
        if _db_is_readable(db_path):
            return db_path, None
        if _is_run_active(run_dir):
            return None, "仿真正在运行中，通信追踪文件尚未生成，请稍后刷新。"
        return None, (
            "该历史记录未开启逐次集合通信追踪（缺少 comm_collectives.csv / comm_messages.csv）。"
            "新提交的 ns-3 仿真在开启「通信追踪」后会自动生成。"
        )

    if _file_sig(coll_csv)[0] == 0 and _is_run_active(run_dir) and not _db_is_readable(db_path):
        return None, "仿真刚启动，通信追踪数据尚未落盘，请稍候几秒再刷新。"

    def source_signature(flow_sig: list[int]) -> str:
        return json.dumps({
            "v": _SCHEMA_VERSION,
            "coll": _file_sig(coll_csv),
            "msg": _file_sig(msg_csv),
            "flow": flow_sig,
            "faults": _file_sig(faults_csv),
        }, separators=(",", ":"))

    if _db_sig_matches(db_path, source_signature(_file_sig(flow_csv))) or _live_db_is_fresh(run_dir, db_path):
        return db_path, None

    build_lock = _get_build_lock(db_path)

    def refresh() -> None:
        if not run_dir.is_dir() or not coll_csv.is_file() or not msg_csv.is_file():
            return
        flow_sig = _file_sig(flow_csv)
        sig = source_signature(flow_sig)
        if _db_sig_matches(db_path, sig) or _live_db_is_fresh(run_dir, db_path):
            return
        tmp_db = _temp_db_path(db_path)
        try:
            _build_comm_trace_db(
                run_dir, ns3_dir, db_path, sig, coll_csv, msg_csv, flow_csv, faults_csv,
                flow_sig != [0, 0],
            )
        except FileNotFoundError as exc:
            # Run deletion or artifact cleanup can race with a background refresh.
            artifacts = {coll_csv, msg_csv, flow_csv, faults_csv, tmp_db}
            if exc.filename is None or Path(exc.filename) not in artifacts:
                raise
            _LOG.debug("Communication trace artifacts disappeared during refresh for %s", run_dir)
        except sqlite3.OperationalError:
            if run_dir.is_dir():
                raise
            _LOG.debug("Run directory disappeared during communication trace refresh for %s", run_dir)
        finally:
            tmp_db.unlink(missing_ok=True)

    if background_refresh and _db_is_readable(db_path):
        if build_lock.acquire(blocking=False):
            def refresh_in_background() -> None:
                try:
                    refresh()
                except Exception:
                    _LOG.exception("Failed to refresh communication trace cache for %s", run_dir)
                finally:
                    build_lock.release()

            try:
                threading.Thread(target=refresh_in_background, daemon=True).start()
            except RuntimeError:
                build_lock.release()
                _LOG.exception("Failed to start communication trace cache refresh for %s", run_dir)
        return db_path, None

    with build_lock:
        refresh()
    if _db_is_readable(db_path):
        return db_path, None
    return None, "通信追踪文件已不可用，请刷新后重试。"


def _temp_db_path(db_path: Path) -> Path:
    return db_path.with_name(f"{db_path.name}.{threading.get_ident()}.tmp")


def _snapshot_id(con: sqlite3.Connection) -> str:
    sig = con.execute("SELECT value FROM meta WHERE key='sig'").fetchone()[0]
    return hashlib.sha256(sig.encode()).hexdigest()


def _build_comm_trace_db(
    run_dir: Path,
    ns3_dir: Path,
    db_path: Path,
    sig: str,
    coll_csv: Path,
    msg_csv: Path,
    flow_csv: Path,
    faults_csv: Path,
    has_subflows: bool,
) -> None:
    topology, gpu_meta = _load_topology_and_roles(run_dir, ns3_dir)
    logical_dims = [int(x) for x in (topology.get("logical_dims") or [])]
    fault_events = _parse_fault_events(faults_csv)

    # Memoize small-cardinality lookups across hundreds of thousands of rows
    ranks_cache: dict[tuple[int, int], tuple[tuple[int, ...], int]] = {}
    domain_cache: dict[tuple[str, tuple[int, ...]], tuple[str, str]] = {}
    layer_cache: dict[tuple[str, str, str], tuple[str, bool]] = {}
    path_edges_cache: dict[str, frozenset[tuple[int, int]]] = {}

    def _get_ranks(mask: int, rank: int) -> tuple[tuple[int, ...], int]:
        ck = (mask, rank)
        res = ranks_cache.get(ck)
        if res is None:
            rlist = _ranks_for_mask(logical_dims, mask, rank)
            res = (tuple(rlist), rlist[0])
            ranks_cache[ck] = res
        return res

    def _get_path_edges(path_str: str) -> frozenset[tuple[int, int]]:
        edges = path_edges_cache.get(path_str)
        if edges is None:
            edges = frozenset(_path_edges(path_str))
            path_edges_cache[path_str] = edges
        return edges

    # Compact list indices for per-collective mutable accumulators
    # [0:coll_kind, 1:group_root, 2:involved_mask, 3:group_seq, 4:ranks_set,
    #  5:comm_type, 6:algo, 7:workload_id, 8:iteration, 9:et_node_id,
    #  10:et_node_name, 11:comm_size_bytes, 12:num_chunks, 13:start_ns, 14:end_ns,
    #  15:rank_timings_list, 16:num_messages, 17:num_subflows, 18:total_wire_bytes,
    #  19:max_slowdown, 20:fault_affected, 21:rerouted, 22:coll_id, 23:ranks_tuple,
    #  24:domain, 25:ranks_json, 26:block_idx, 27:layer_label]
    merged: dict[tuple[Any, ...], list[Any]] = {}
    rank_ds_to_key: dict[tuple[int, int], tuple[Any, ...]] = {}
    max_t_ns = 0

    # 1. Read comm_collectives.csv using positional csv.reader (4-5x faster than DictReader)
    with coll_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header:
            hidx = {name.strip(): i for i, name in enumerate(header)}
            i_rank = hidx["rank"]
            i_kind = hidx["coll_kind"]
            i_gseq = hidx["group_seq"]
            i_mask = hidx["involved_mask"]
            i_ds = hidx["dataset_id"]
            i_wid = hidx.get("workload_id", -1)
            i_iter = hidx["iteration"]
            i_eid = hidx["et_node_id"]
            i_ename = hidx.get("et_node_name", -1)
            i_ctype = hidx.get("comm_type", -1)
            i_algo = hidx.get("algo", -1)
            i_csz = hidx["comm_size_bytes"]
            i_chunks = hidx["num_chunks"]
            i_start = hidx["start_ns"]
            i_end = hidx["end_ns"]
            min_cols = max(i_rank, i_kind, i_gseq, i_mask, i_ds, i_iter, i_eid, i_csz, i_chunks, i_start, i_end) + 1

            _int = int
            for row in reader:
                if len(row) < min_cols:
                    continue
                try:
                    rank = _int(row[i_rank])
                    coll_kind = row[i_kind]
                    group_seq = _int(row[i_gseq])
                    involved_mask = _int(row[i_mask])
                    dataset_id = _int(row[i_ds])
                    iteration = _int(row[i_iter])
                    et_node_id = _int(row[i_eid])
                    comm_size = _int(row[i_csz])
                    num_chunks = _int(row[i_chunks])
                    start_ns = _int(row[i_start])
                    end_ns = _int(row[i_end])
                except ValueError:
                    continue

                if end_ns > max_t_ns:
                    max_t_ns = end_ns

                if coll_kind == "P2P":
                    ranks_t = (rank,)
                    group_root = rank
                    key = ("P2P", rank, dataset_id, 0)
                else:
                    ranks_t, group_root = _get_ranks(involved_mask, rank)
                    key = ("COLL", group_root, involved_mask, group_seq)

                rank_ds_to_key[(rank, dataset_id)] = key
                rec = merged.get(key)
                if rec is None:
                    workload_id = row[i_wid] if i_wid >= 0 else ""
                    et_node_name = row[i_ename] if i_ename >= 0 else ""
                    comm_type = row[i_ctype] if i_ctype >= 0 else ""
                    algo = row[i_algo] if i_algo >= 0 else ""
                    merged[key] = [
                        coll_kind, group_root, involved_mask, group_seq,
                        None if coll_kind != "P2P" else {rank},
                        comm_type, algo, workload_id, iteration, et_node_id,
                        et_node_name, comm_size, num_chunks, start_ns, end_ns,
                        [(rank, start_ns, end_ns)],
                        0, 0, 0, 1.0, 0, 0,
                        0, ranks_t, "", "", -1, "",
                    ]
                else:
                    if rec[4] is not None:
                        rec[4].add(rank)
                    rec[15].append((rank, start_ns, end_ns))
                    if start_ns < rec[13]:
                        rec[13] = start_ns
                    if end_ns > rec[14]:
                        rec[14] = end_ns
                    if num_chunks > rec[12]:
                        rec[12] = num_chunks

    # Assign chronological coll_ids and semantic block/layer labels
    ordered_recs = sorted(
        merged.values(),
        key=lambda r: (r[13], r[8], r[9], r[1]),
    )
    # 1-indexed array for O(1) lookup by coll_id during subflow scan
    coll_by_id: list[list[Any] | None] = [None] * (len(ordered_recs) + 1)
    block_counters: dict[tuple[int, int], int] = {}

    for idx, rec in enumerate(ordered_recs, start=1):
        rec[22] = idx
        coll_by_id[idx] = rec
        ranks_t = tuple(sorted(rec[4])) if rec[4] is not None else rec[23]
        rec[23] = ranks_t
        dk = (rec[0], ranks_t)
        dom_json = domain_cache.get(dk)
        if dom_json is None:
            dom = _infer_domain(rec[0], list(ranks_t), gpu_meta)
            rjson = json.dumps(list(ranks_t), separators=(",", ":"))
            dom_json = (dom, rjson)
            domain_cache[dk] = dom_json
        rec[24] = dom_json[0]
        rec[25] = dom_json[1]

        lk = (rec[10], rec[5], rec[0])
        lbl_sb = layer_cache.get(lk)
        if lbl_sb is None:
            lbl_sb = _parse_layer_name(rec[10], rec[5], rec[0])
            layer_cache[lk] = lbl_sb
        op_lbl, starts_block = lbl_sb
        bk_key = (rec[1], rec[8])
        if starts_block:
            blk = block_counters.get(bk_key, -1) + 1
            block_counters[bk_key] = blk
        else:
            blk = block_counters.get(bk_key, -1)
        rec[26] = blk
        if blk >= 0 and op_lbl not in ("Embedding", "LM Head") and not op_lbl.startswith("PP "):
            rec[27] = f"Block #{blk} · {op_lbl}"
        else:
            rec[27] = op_lbl

    # Map (rank, dataset_id) -> coll_id directly (eliminates nested dict lookups in pass 2)
    rank_ds_to_coll_id: dict[tuple[int, int], int] = {
        rd: merged[k][22] for rd, k in rank_ds_to_key.items()
    }
    del rank_ds_to_key
    del merged

    fault_windows = _build_fault_windows(fault_events, max_t_ns)
    has_fault_windows = bool(fault_windows)
    fw_min_start = min((fw["start_ns"] for fw in fault_windows), default=0)
    fw_max_end = max((fw["end_ns"] for fw in fault_windows), default=-1)
    # Pre-unpack fault windows into tuples for fast loop evaluation
    fw_tuples = [
        (fw["start_ns"], fw["end_ns"], fw["src"], fw["dst"], fw["direction"] == "both", f"{fw['fault_id']}:{fw['kind']}")
        for fw in fault_windows
    ]

    def _fast_fault_hit(path_start: str, path_end: str, start_ns: int, end_ns: int) -> str:
        if end_ns < fw_min_start or start_ns > fw_max_end:
            return ""
        edges = _get_path_edges(path_start)
        edges_end = _get_path_edges(path_end) if (path_end and path_end != path_start) else None
        hits: list[str] = []
        for fs, fe, fsrc, fdst, is_both, flabel in fw_tuples:
            if end_ns < fs or start_ns > fe:
                continue
            matched = (
                (fsrc, fdst) in edges
                or (is_both and (fdst, fsrc) in edges)
                or (edges_end is not None and ((fsrc, fdst) in edges_end or (is_both and (fdst, fsrc) in edges_end)))
            )
            if matched:
                hits.append(flabel)
        return ";".join(hits) if hits else ""

    # 2. Open SQLite database early and stream messages/subflows in batches
    tmp_db = _temp_db_path(db_path)
    if tmp_db.exists():
        tmp_db.unlink()
    con = sqlite3.connect(str(tmp_db))
    total_messages = 0
    total_subflows = 0
    try:
        con.execute("PRAGMA journal_mode = OFF")
        con.execute("PRAGMA synchronous = OFF")
        con.execute("PRAGMA temp_store = MEMORY")
        con.execute("PRAGMA cache_size = -64000")
        con.execute("PRAGMA locking_mode = EXCLUSIVE")
        con.executescript("""
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE collectives (
                coll_id INTEGER PRIMARY KEY,
                coll_kind TEXT,
                group_root INTEGER,
                involved_mask INTEGER,
                group_seq INTEGER,
                ranks_json TEXT,
                domain TEXT,
                comm_type TEXT,
                algo TEXT,
                workload_id TEXT,
                iteration INTEGER,
                et_node_id INTEGER,
                et_node_name TEXT,
                layer_label TEXT,
                block_idx INTEGER,
                comm_size_bytes INTEGER,
                num_chunks INTEGER,
                start_ns INTEGER,
                end_ns INTEGER,
                duration_ns INTEGER,
                skew_ns INTEGER,
                num_messages INTEGER,
                num_subflows INTEGER,
                total_wire_bytes INTEGER,
                max_slowdown REAL,
                fault_affected INTEGER,
                rerouted INTEGER,
                rank_timings_json TEXT
            );
            CREATE TABLE messages (
                msg_id INTEGER PRIMARY KEY,
                coll_id INTEGER,
                rank INTEGER,
                dataset_id INTEGER,
                stream_id INTEGER,
                chunk_idx INTEGER,
                phase_idx INTEGER,
                phase_op TEXT,
                step_idx INTEGER,
                nccl_fid INTEGER,
                src INTEGER,
                dst INTEGER,
                pxn_proxy INTEGER,
                size_bytes INTEGER,
                subflow_cnt INTEGER,
                start_ns INTEGER,
                end_ns INTEGER,
                min_fct_ns INTEGER,
                max_fct_ns INTEGER,
                paths_summary TEXT
            );
            CREATE TABLE subflows (
                sf_id INTEGER PRIMARY KEY,
                msg_id INTEGER,
                coll_id INTEGER,
                leg INTEGER,
                src INTEGER,
                dst INTEGER,
                sport INTEGER,
                dport INTEGER,
                size_bytes INTEGER,
                start_ns INTEGER,
                end_ns INTEGER,
                fct_ns INTEGER,
                standalone_fct_ns INTEGER,
                slowdown REAL,
                path_start TEXT,
                path_end TEXT,
                rerouted INTEGER,
                fault_hit TEXT
            );
        """)

        # 2a. Stream comm_messages.csv directly into SQLite in chunks
        msg_id_to_coll_id: dict[int, int] = {}
        msg_insert_sql = "INSERT OR REPLACE INTO messages VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
        msg_batch: list[tuple[Any, ...]] = []
        with msg_csv.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if header:
                hidx = {name.strip(): i for i, name in enumerate(header)}
                i_mid = hidx["msg_id"]
                i_rank = hidx["rank"]
                i_ds = hidx["dataset_id"]
                i_sid = hidx["stream_id"]
                i_cidx = hidx["chunk_idx"]
                i_pidx = hidx["phase_idx"]
                i_pop = hidx.get("phase_op", -1)
                i_stidx = hidx["step_idx"]
                i_nfid = hidx["nccl_fid"]
                i_src = hidx["src"]
                i_dst = hidx["dst"]
                i_pxn = hidx["pxn_proxy"]
                i_sz = hidx["size_bytes"]
                i_sfc = hidx["subflow_cnt"]
                i_start = hidx["start_ns"]
                i_end = hidx["end_ns"]
                i_minf = hidx["min_subflow_fct_ns"]
                i_maxf = hidx["max_subflow_fct_ns"]
                i_paths = hidx.get("paths_summary", -1)
                min_cols = max(
                    i_mid, i_rank, i_ds, i_sid, i_cidx, i_pidx, i_stidx, i_nfid,
                    i_src, i_dst, i_pxn, i_sz, i_sfc, i_start, i_end, i_minf, i_maxf,
                ) + 1

                _int = int
                _get_cid = rank_ds_to_coll_id.get
                for row in reader:
                    if len(row) < min_cols:
                        continue
                    try:
                        msg_id = _int(row[i_mid])
                        rank = _int(row[i_rank])
                        dataset_id = _int(row[i_ds])
                        stream_id = _int(row[i_sid])
                        chunk_idx = _int(row[i_cidx])
                        phase_idx = _int(row[i_pidx])
                        step_idx = _int(row[i_stidx])
                        nccl_fid = _int(row[i_nfid])
                        src = _int(row[i_src])
                        dst = _int(row[i_dst])
                        pxn_proxy = _int(row[i_pxn])
                        size_bytes = _int(row[i_sz])
                        subflow_cnt = _int(row[i_sfc])
                        start_ns = _int(row[i_start])
                        end_ns = _int(row[i_end])
                        min_fct = _int(row[i_minf])
                        max_fct = _int(row[i_maxf])
                    except ValueError:
                        continue

                    phase_op = row[i_pop] if i_pop >= 0 else ""
                    paths_summary = row[i_paths] if i_paths >= 0 else ""

                    coll_id = _get_cid((rank, dataset_id), 0)
                    msg_id_to_coll_id[msg_id] = coll_id

                    if coll_id:
                        rec = coll_by_id[coll_id]
                        rec[16] += 1
                        rec[18] += size_bytes
                        if rec[0] == "P2P":
                            rec[4].add(dst)
                            ranks_t = tuple(sorted(rec[4]))
                            rec[23] = ranks_t
                            rec[25] = json.dumps(list(ranks_t), separators=(",", ":"))
                            rec[27] = f"PP Send GPU {src} → GPU {dst}"
                        if not has_subflows:
                            rec[17] += subflow_cnt
                            if has_fault_windows and paths_summary:
                                for entry in paths_summary.split(";"):
                                    pstr = entry.split("*", 1)[0]
                                    if _fast_fault_hit(pstr, pstr, start_ns, end_ns):
                                        rec[20] = 1

                    msg_batch.append((
                        msg_id, coll_id, rank, dataset_id, stream_id, chunk_idx,
                        phase_idx, phase_op, step_idx, nccl_fid, src, dst, pxn_proxy,
                        size_bytes, subflow_cnt, start_ns, end_ns, min_fct, max_fct,
                        paths_summary,
                    ))
                    if len(msg_batch) >= _BATCH_SIZE:
                        con.executemany(msg_insert_sql, msg_batch)
                        total_messages += len(msg_batch)
                        msg_batch.clear()

        if msg_batch:
            con.executemany(msg_insert_sql, msg_batch)
            total_messages += len(msg_batch)
            msg_batch.clear()
        del rank_ds_to_coll_id

        # 2b. Stream comm_subflows.csv (if ENABLE_COMM_TRACE == 2) directly into SQLite
        if has_subflows:
            sf_insert_sql = (
                "INSERT INTO subflows (msg_id,coll_id,leg,src,dst,sport,dport,size_bytes,"
                "start_ns,end_ns,fct_ns,standalone_fct_ns,slowdown,path_start,path_end,"
                "rerouted,fault_hit) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
            )
            sf_batch: list[tuple[Any, ...]] = []
            with flow_csv.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.reader(fh)
                header = next(reader, None)
                if header:
                    hidx = {name.strip(): i for i, name in enumerate(header)}
                    i_mid = hidx["msg_id"]
                    i_leg = hidx["leg"]
                    i_src = hidx["src"]
                    i_dst = hidx["dst"]
                    i_sp = hidx["sport"]
                    i_dp = hidx["dport"]
                    i_sz = hidx["size_bytes"]
                    i_start = hidx["start_ns"]
                    i_fct = hidx["fct_ns"]
                    i_sfct = hidx["standalone_fct_ns"]
                    i_ps = hidx.get("path_start", -1)
                    i_pe = hidx.get("path_end", -1)
                    min_cols = max(i_mid, i_leg, i_src, i_dst, i_sp, i_dp, i_sz, i_start, i_fct, i_sfct) + 1

                    _int = int
                    _get_mcid = msg_id_to_coll_id.get
                    for row in reader:
                        if len(row) < min_cols:
                            continue
                        try:
                            msg_id = _int(row[i_mid])
                            leg = _int(row[i_leg])
                            src = _int(row[i_src])
                            dst = _int(row[i_dst])
                            sport = _int(row[i_sp])
                            dport = _int(row[i_dp])
                            size_bytes = _int(row[i_sz])
                            start_ns = _int(row[i_start])
                            fct_ns = _int(row[i_fct])
                            standalone_ns = _int(row[i_sfct])
                        except ValueError:
                            continue

                        path_start = row[i_ps] if i_ps >= 0 else ""
                        path_end = row[i_pe] if i_pe >= 0 else ""
                        end_ns = start_ns + fct_ns
                        slowdown = int((fct_ns * 1000) / standalone_ns + 0.5) / 1000.0 if standalone_ns > 0 else 1.0
                        rerouted = 1 if (path_start and path_end and path_start != path_end) else 0
                        fault_hit = _fast_fault_hit(path_start, path_end, start_ns, end_ns) if has_fault_windows else ""
                        coll_id = _get_mcid(msg_id, 0)

                        if coll_id:
                            rec = coll_by_id[coll_id]
                            rec[17] += 1
                            if slowdown > rec[19]:
                                rec[19] = slowdown
                            if fault_hit:
                                rec[20] = 1
                            if rerouted:
                                rec[21] = 1

                        sf_batch.append((
                            msg_id, coll_id, leg, src, dst, sport, dport, size_bytes,
                            start_ns, end_ns, fct_ns, standalone_ns, slowdown,
                            path_start, path_end, rerouted, fault_hit,
                        ))
                        if len(sf_batch) >= _BATCH_SIZE:
                            con.executemany(sf_insert_sql, sf_batch)
                            total_subflows += len(sf_batch)
                            sf_batch.clear()

            if sf_batch:
                con.executemany(sf_insert_sql, sf_batch)
                total_subflows += len(sf_batch)
                sf_batch.clear()
        del msg_id_to_coll_id

        # 3. Insert collectives table
        coll_insert_sql = "INSERT OR REPLACE INTO collectives VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
        coll_batch: list[tuple[Any, ...]] = []
        full_start_ns = None
        full_end_ns = 0
        for r in ordered_recs:
            rt_list = r[15]
            if len(rt_list) > 1:
                min_s = rt_list[0][1]
                max_s = min_s
                for _, s_val, _ in rt_list:
                    if s_val < min_s:
                        min_s = s_val
                    elif s_val > max_s:
                        max_s = s_val
                skew_ns = max_s - min_s
            else:
                skew_ns = 0
            dur_ns = r[14] - r[13]
            if dur_ns < 0:
                dur_ns = 0
            if full_start_ns is None or r[13] < full_start_ns:
                full_start_ns = r[13]
            if r[14] > full_end_ns:
                full_end_ns = r[14]
            rt_json = "{" + ",".join(f'"{rk}":[{st},{en}]' for rk, st, en in rt_list) + "}"
            coll_batch.append((
                r[22], r[0], r[1], r[2], r[3], r[25], r[24],
                r[5], r[6], r[7], r[8], r[9], r[10], r[27],
                r[26], r[11], r[12], r[13], r[14], dur_ns, skew_ns,
                r[16], r[17], r[18], round(r[19], 3), r[20], r[21],
                rt_json,
            ))
            if len(coll_batch) >= _BATCH_SIZE:
                con.executemany(coll_insert_sql, coll_batch)
                coll_batch.clear()
        if coll_batch:
            con.executemany(coll_insert_sql, coll_batch)
            coll_batch.clear()

        con.executescript("""
            CREATE INDEX idx_coll_time ON collectives(start_ns, end_ns);
            CREATE INDEX idx_coll_iter ON collectives(iteration, start_ns);
            CREATE INDEX idx_coll_fault ON collectives(fault_affected, start_ns);
            CREATE INDEX idx_msg_coll ON messages(coll_id, phase_idx, step_idx, start_ns);
            CREATE INDEX idx_sf_coll ON subflows(coll_id, start_ns);
            CREATE INDEX idx_sf_msg ON subflows(msg_id, leg);
            CREATE INDEX idx_sf_time ON subflows(start_ns, end_ns);
        """)

        meta_items = [
            ("sig", sig),
            ("full_start_ns", str(full_start_ns or 0)),
            ("full_end_ns", str(full_end_ns)),
            ("total_collectives", str(len(ordered_recs))),
            ("total_messages", str(total_messages)),
            ("total_subflows", str(total_subflows)),
            ("has_subflows", "1" if has_subflows else "0"),
            ("topology_json", json.dumps(topology)),
            ("fault_events_json", json.dumps(fault_events)),
        ]
        con.executemany("INSERT INTO meta VALUES (?,?)", meta_items)
        con.commit()
    finally:
        con.close()

    # An open source file may still be readable after cleanup unlinks it. Do not
    # publish a replacement snapshot if a trace CSV used by this build disappeared.
    if not coll_csv.is_file() or not msg_csv.is_file() or (has_subflows and not flow_csv.is_file()):
        return
    tmp_db.replace(db_path)


def _row_to_coll_summary(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "coll_id": row["coll_id"],
        "coll_kind": row["coll_kind"],
        "ranks": json.loads(row["ranks_json"]),
        "domain": row["domain"],
        "comm_type": row["comm_type"],
        "algo": row["algo"],
        "workload_id": row["workload_id"],
        "iteration": row["iteration"],
        "et_node_id": row["et_node_id"],
        "et_node_name": row["et_node_name"],
        "layer_label": row["layer_label"],
        "block_idx": row["block_idx"],
        "comm_size_bytes": row["comm_size_bytes"],
        "num_chunks": row["num_chunks"],
        "start_ns": row["start_ns"],
        "end_ns": row["end_ns"],
        "duration_ns": row["duration_ns"],
        "skew_ns": row["skew_ns"],
        "num_messages": row["num_messages"],
        "num_subflows": row["num_subflows"],
        "total_wire_bytes": row["total_wire_bytes"],
        "max_slowdown": row["max_slowdown"],
        "fault_affected": bool(row["fault_affected"]),
        "rerouted": bool(row["rerouted"]),
    }


def get_comm_trace_overview(run_dir: Path, ns3_dir: Path) -> dict[str, Any]:
    db_path, reason = ensure_comm_trace_db(run_dir, ns3_dir, background_refresh=True)
    if db_path is None:
        return {"available": False, "reason": reason}

    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    try:
        meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
        iters = [
            {
                "iteration": r["iteration"],
                "workload_id": r["workload_id"],
                "start_ns": r["min_s"],
                "end_ns": r["max_e"],
                "count": r["cnt"],
                "total_bytes": r["sum_b"],
                "fault_count": r["f_cnt"],
                "max_duration_ns": r["max_d"],
            }
            for r in con.execute("""
                SELECT iteration,
                       MIN(workload_id) AS workload_id,
                       MIN(start_ns) AS min_s,
                       MAX(end_ns) AS max_e,
                       COUNT(*) AS cnt,
                       SUM(total_wire_bytes) AS sum_b,
                       SUM(fault_affected) AS f_cnt,
                       MAX(duration_ns) AS max_d
                FROM collectives
                GROUP BY iteration
                ORDER BY iteration ASC
            """).fetchall()
        ]
        by_domain = [
            {"domain": r["domain"], "count": r["cnt"], "bytes": r["sum_b"], "fault_count": r["f_cnt"]}
            for r in con.execute("""
                SELECT domain, COUNT(*) AS cnt, SUM(total_wire_bytes) AS sum_b, SUM(fault_affected) AS f_cnt
                FROM collectives GROUP BY domain ORDER BY cnt DESC
            """).fetchall()
        ]
        by_type = [
            {"comm_type": r["comm_type"], "count": r["cnt"], "bytes": r["sum_b"]}
            for r in con.execute("""
                SELECT comm_type, COUNT(*) AS cnt, SUM(total_wire_bytes) AS sum_b
                FROM collectives GROUP BY comm_type ORDER BY cnt DESC
            """).fetchall()
        ]
        fault_colls = con.execute("SELECT COUNT(*) FROM collectives WHERE fault_affected = 1").fetchone()[0]
        rerouted_colls = con.execute("SELECT COUNT(*) FROM collectives WHERE rerouted = 1").fetchone()[0]
    finally:
        con.close()

    topology, _ = _load_topology_and_roles(run_dir, ns3_dir)
    if not topology.get("links") and meta.get("topology_json"):
        topology = json.loads(meta["topology_json"])

    return {
        "available": True,
        "full_range_ns": [int(meta["full_start_ns"]), int(meta["full_end_ns"])],
        "total_collectives": int(meta["total_collectives"]),
        "total_messages": int(meta["total_messages"]),
        "total_subflows": int(meta["total_subflows"]),
        "has_subflows": meta.get("has_subflows") == "1",
        "fault_affected_collectives": int(fault_colls),
        "rerouted_collectives": int(rerouted_colls),
        "topology": topology,
        "fault_events": json.loads(meta["fault_events_json"]),
        "iterations": iters,
        "by_domain": by_domain,
        "by_type": by_type,
    }


def list_collectives(
    run_dir: Path,
    ns3_dir: Path,
    *,
    iteration: int | None = None,
    domain: str | None = None,
    comm_type: str | None = None,
    fault_only: bool = False,
    query: str | None = None,
    start_ns: int | None = None,
    end_ns: int | None = None,
    sort_by: str = "time",
    limit: int = 100,
    offset: int = 0,
) -> dict[str, Any]:
    db_path, reason = ensure_comm_trace_db(run_dir, ns3_dir, background_refresh=True)
    if db_path is None:
        return {"available": False, "reason": reason}

    limit = max(1, min(500, int(limit)))
    offset = max(0, int(offset))
    where: list[str] = []
    params: list[Any] = []
    if iteration is not None:
        where.append("iteration = ?")
        params.append(int(iteration))
    if domain and domain != "ALL":
        where.append("domain = ?")
        params.append(domain)
    if comm_type and comm_type != "ALL":
        where.append("comm_type = ?")
        params.append(comm_type)
    if fault_only:
        where.append("fault_affected = 1")
    if query:
        q = f"%{query.strip()}%"
        where.append("(layer_label LIKE ? OR et_node_name LIKE ? OR workload_id LIKE ? OR algo LIKE ?)")
        params.extend([q, q, q, q])
    if start_ns is not None:
        where.append("end_ns >= ?")
        params.append(int(start_ns))
    if end_ns is not None:
        where.append("start_ns <= ?")
        params.append(int(end_ns))

    clause = ("WHERE " + " AND ".join(where)) if where else ""
    order_map = {
        "time": "start_ns ASC, coll_id ASC",
        "duration": "duration_ns DESC, start_ns ASC",
        "slowdown": "max_slowdown DESC, duration_ns DESC",
        "bytes": "total_wire_bytes DESC, start_ns ASC",
    }
    order_sql = order_map.get(sort_by, order_map["time"])

    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    try:
        total = con.execute(f"SELECT COUNT(*) FROM collectives {clause}", params).fetchone()[0]
        rows = con.execute(
            f"SELECT * FROM collectives {clause} ORDER BY {order_sql} LIMIT ? OFFSET ?",
            [*params, limit, offset],
        ).fetchall()
    finally:
        con.close()

    return {
        "available": True,
        "total": int(total),
        "limit": limit,
        "offset": offset,
        "items": [_row_to_coll_summary(r) for r in rows],
    }


def _iter_frame_flows(
    con: sqlite3.Connection, coll_ids: list[int], *, use_subflows: bool,
) -> Iterator[sqlite3.Row]:
    # Keep each query below SQLite's legacy 999-parameter limit for large batches.
    columns, table, order = (
        ("coll_id, size_bytes, path_start, fault_hit", "subflows", "sf_id")
        if use_subflows else ("coll_id, size_bytes, paths_summary", "messages", "msg_id")
    )
    for start in range(0, len(coll_ids), 600):
        chunk = coll_ids[start:start + 600]
        placeholders = ",".join("?" for _ in chunk)
        yield from con.execute(
            f"SELECT {columns} FROM {table} WHERE coll_id IN ({placeholders}) ORDER BY {order}", chunk
        )


def get_collective_frames(
    run_dir: Path,
    ns3_dir: Path,
    *,
    iteration: int | None = None,
    domain: str | None = None,
    comm_type: str | None = None,
    fault_only: bool = False,
    query: str | None = None,
    limit: int = 400,
    offset: int = 0,
    whole_iteration: bool = False,
) -> dict[str, Any]:
    """Return lightweight per-collective topology frames for smooth collective-by-collective playback."""
    db_path, reason = ensure_comm_trace_db(run_dir, ns3_dir, background_refresh=True)
    if db_path is None:
        return {"available": False, "reason": reason}

    limit = max(1, min(600, int(limit)))
    whole_iteration = whole_iteration and iteration is not None
    offset = 0 if whole_iteration else max(0, int(offset))
    where: list[str] = []
    params: list[Any] = []
    if iteration is not None:
        where.append("iteration = ?")
        params.append(int(iteration))
    if domain and domain != "ALL":
        where.append("domain = ?")
        params.append(domain)
    if comm_type and comm_type != "ALL":
        where.append("comm_type = ?")
        params.append(comm_type)
    if fault_only:
        where.append("fault_affected = 1")
    if query:
        q = f"%{query.strip()}%"
        where.append("(layer_label LIKE ? OR et_node_name LIKE ? OR workload_id LIKE ? OR algo LIKE ?)")
        params.extend([q, q, q, q])

    clause = ("WHERE " + " AND ".join(where)) if where else ""

    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    try:
        snapshot_id = _snapshot_id(con)
        total = con.execute(f"SELECT COUNT(*) FROM collectives {clause}", params).fetchone()[0]
        if whole_iteration:
            limit = total
        crows = con.execute(
            f"SELECT * FROM collectives {clause} ORDER BY start_ns ASC, coll_id ASC LIMIT ? OFFSET ?",
            [*params, limit, offset],
        ).fetchall()
        coll_ids = [int(r["coll_id"]) for r in crows]
        has_sf = con.execute("SELECT value FROM meta WHERE key='has_subflows'").fetchone()
        use_sf = bool(has_sf and has_sf[0] == "1")

        # Aggregate path edges for the selected collectives.
        edges_by_coll: dict[int, dict[tuple[int, int], list[Any]]] = {}
        arrows_by_coll: dict[int, list[list[Any]]] = {}
        if coll_ids:
            if use_sf:
                for sr in _iter_frame_flows(con, coll_ids, use_subflows=True):
                    cid = int(sr["coll_id"])
                    pstr = sr["path_start"] or ""
                    fhit = 1 if sr["fault_hit"] else 0
                    sz = int(sr["size_bytes"])
                    emap = edges_by_coll.setdefault(cid, {})
                    hops = [int(x) for x in pstr.split(">") if x.isdigit()]
                    for i in range(len(hops) - 1):
                        u, v = hops[i], hops[i + 1]
                        ek = (u, v) if u < v else (v, u)
                        acc = emap.get(ek)
                        if acc is None:
                            emap[ek] = [ek[0], ek[1], sz, 1, fhit]
                        else:
                            acc[2] += sz
                            acc[3] += 1
                            if fhit:
                                acc[4] = 1
                    alist = arrows_by_coll.setdefault(cid, [])
                    if len(hops) >= 2 and len(alist) < 16:
                        alist.append([hops, fhit])
            else:
                for mr in _iter_frame_flows(con, coll_ids, use_subflows=False):
                    cid = int(mr["coll_id"])
                    sz = int(mr["size_bytes"])
                    emap = edges_by_coll.setdefault(cid, {})
                    alist = arrows_by_coll.setdefault(cid, [])
                    for ent in (mr["paths_summary"] or "").split(";"):
                        pstr = ent.split("*")[0]
                        hops = [int(x) for x in pstr.split(">") if x.isdigit()]
                        for i in range(len(hops) - 1):
                            u, v = hops[i], hops[i + 1]
                            ek = (u, v) if u < v else (v, u)
                            acc = emap.get(ek)
                            if acc is None:
                                emap[ek] = [ek[0], ek[1], sz, 1, 0]
                            else:
                                acc[2] += sz
                                acc[3] += 1
                        if len(hops) >= 2 and len(alist) < 16:
                            alist.append([hops, 0])
    finally:
        con.close()

    frames: list[dict[str, Any]] = []
    for r in crows:
        cid = int(r["coll_id"])
        item = _row_to_coll_summary(r)
        item["edges"] = list(edges_by_coll.get(cid, {}).values())
        item["arrows"] = arrows_by_coll.get(cid, [])
        frames.append(item)

    return {
        "available": True,
        "snapshot_id": snapshot_id,
        "whole_iteration": whole_iteration,
        "total": int(total),
        "limit": limit,
        "offset": offset,
        "frames": frames,
    }


def get_snapshot_at(run_dir: Path, ns3_dir: Path, t_ns: int) -> dict[str, Any]:
    """Return all collectives and concrete in-flight flows (QPs) active at timestamp ``t_ns``."""
    db_path, reason = ensure_comm_trace_db(run_dir, ns3_dir, background_refresh=True)
    if db_path is None:
        return {"available": False, "reason": reason}

    t_ns = int(t_ns)
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    try:
        snapshot_id = _snapshot_id(con)
        active_rows = con.execute(
            "SELECT * FROM collectives WHERE start_ns <= ? AND end_ns >= ? ORDER BY start_ns ASC, coll_id ASC LIMIT 64",
            (t_ns, t_ns),
        ).fetchall()
        exact = True
        if not active_rows:
            # If paused inside a compute gap, return the nearest next (or previous) collective
            exact = False
            nxt = con.execute(
                "SELECT * FROM collectives WHERE start_ns >= ? ORDER BY start_ns ASC LIMIT 4",
                (t_ns,),
            ).fetchall()
            if nxt:
                active_rows = nxt
            else:
                active_rows = con.execute(
                    "SELECT * FROM collectives WHERE end_ns <= ? ORDER BY end_ns DESC LIMIT 4",
                    (t_ns,),
                ).fetchall()

        inflight_flows = [
            dict(r)
            for r in con.execute(
                "SELECT * FROM subflows WHERE start_ns <= ? AND end_ns >= ? ORDER BY start_ns ASC LIMIT 256",
                (t_ns, t_ns),
            ).fetchall()
        ]
    finally:
        con.close()

    return {
        "available": True,
        "snapshot_id": snapshot_id,
        "t_ns": t_ns,
        "exact_match": exact,
        "collectives": [_row_to_coll_summary(r) for r in active_rows],
        "inflight_flows": inflight_flows,
    }


def _load_nccl_meta(ns3_dir: Path, algo: str) -> dict[str, Any] | None:
    if not algo.startswith("NCCL:"):
        return None
    base = algo[len("NCCL:"):]
    meta_file = ns3_dir / "nccl_custom" / f"{base}.meta.json"
    if not meta_file.is_file():
        return None
    try:
        return json.loads(meta_file.read_text(encoding="utf-8"))
    except Exception:
        return None


def get_collective_detail(
    run_dir: Path, ns3_dir: Path, coll_id: int, *, snapshot_id: str | None = None,
) -> dict[str, Any]:
    """Return full per-step, per-message, per-subflow (QP) and link aggregation for one collective."""
    db_path, reason = ensure_comm_trace_db(run_dir, ns3_dir, background_refresh=True)
    if db_path is None:
        return {"available": False, "reason": reason}

    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    try:
        # IDs are assigned chronologically on each build and can shift between snapshots.
        if snapshot_id is not None and _snapshot_id(con) != snapshot_id:
            return {"available": False, "snapshot_changed": True}
        crow = con.execute("SELECT * FROM collectives WHERE coll_id = ?", (int(coll_id),)).fetchone()
        if crow is None:
            return {"available": False, "reason": f"未找到集合通信 #{coll_id}"}
        total_colls = int(con.execute("SELECT value FROM meta WHERE key='total_collectives'").fetchone()[0])
        msg_rows = con.execute(
            "SELECT * FROM messages WHERE coll_id = ? ORDER BY phase_idx ASC, step_idx ASC, start_ns ASC, msg_id ASC",
            (int(coll_id),),
        ).fetchall()
        sf_rows = con.execute(
            "SELECT * FROM subflows WHERE coll_id = ? ORDER BY start_ns ASC, sf_id ASC",
            (int(coll_id),),
        ).fetchall()
    finally:
        con.close()

    summary = _row_to_coll_summary(crow)
    summary["rank_timings"] = json.loads(crow["rank_timings_json"])
    summary["prev_coll_id"] = (coll_id - 1) if coll_id > 1 else None
    summary["next_coll_id"] = (coll_id + 1) if coll_id < total_colls else None
    summary["total_collectives"] = total_colls

    sf_by_msg: dict[int, list[dict[str, Any]]] = {}
    edge_agg: dict[tuple[int, int], dict[str, Any]] = {}
    all_subflows: list[dict[str, Any]] = []

    for r in sf_rows:
        sf = {
            "sf_id": r["sf_id"],
            "msg_id": r["msg_id"],
            "leg": r["leg"],
            "src": r["src"],
            "dst": r["dst"],
            "sport": r["sport"],
            "dport": r["dport"],
            "size_bytes": r["size_bytes"],
            "start_ns": r["start_ns"],
            "end_ns": r["end_ns"],
            "fct_ns": r["fct_ns"],
            "standalone_fct_ns": r["standalone_fct_ns"],
            "slowdown": r["slowdown"],
            "path_start": r["path_start"],
            "path_end": r["path_end"],
            "hops": [int(x) for x in r["path_start"].split(">") if x.isdigit()],
            "rerouted": bool(r["rerouted"]),
            "fault_hit": r["fault_hit"],
        }
        sf_by_msg.setdefault(r["msg_id"], []).append(sf)
        all_subflows.append(sf)

        for u, v in _path_edges(r["path_start"]):
            ea = edge_agg.get((u, v))
            if ea is None:
                ea = {"src": u, "dst": v, "bytes": 0, "flows": 0, "max_slowdown": 1.0, "fault_hit": False}
                edge_agg[(u, v)] = ea
            ea["bytes"] += r["size_bytes"]
            ea["flows"] += 1
            if r["slowdown"] > ea["max_slowdown"]:
                ea["max_slowdown"] = r["slowdown"]
            if r["fault_hit"]:
                ea["fault_hit"] = True

    # Group messages into phases -> steps
    phases_map: dict[tuple[int, str], dict[int, list[dict[str, Any]]]] = {}
    messages_list: list[dict[str, Any]] = []
    for r in msg_rows:
        m_sfs = sf_by_msg.get(r["msg_id"], [])
        # Annotate subflows with phase/step so flat flow inspector shows order
        for sf in m_sfs:
            sf["phase_idx"] = r["phase_idx"]
            sf["phase_op"] = r["phase_op"]
            sf["step_idx"] = r["step_idx"]
            sf["chunk_idx"] = r["chunk_idx"]
            sf["nccl_fid"] = r["nccl_fid"]
            sf["pxn_proxy"] = r["pxn_proxy"]
        msg_obj = {
            "msg_id": r["msg_id"],
            "rank": r["rank"],
            "stream_id": r["stream_id"],
            "chunk_idx": r["chunk_idx"],
            "phase_idx": r["phase_idx"],
            "phase_op": r["phase_op"],
            "step_idx": r["step_idx"],
            "nccl_fid": r["nccl_fid"],
            "src": r["src"],
            "dst": r["dst"],
            "pxn_proxy": r["pxn_proxy"],
            "size_bytes": r["size_bytes"],
            "subflow_cnt": r["subflow_cnt"],
            "start_ns": r["start_ns"],
            "end_ns": r["end_ns"],
            "min_fct_ns": r["min_fct_ns"],
            "max_fct_ns": r["max_fct_ns"],
            "paths_summary": r["paths_summary"],
            "subflows": m_sfs,
        }
        messages_list.append(msg_obj)
        pk = (r["phase_idx"], r["phase_op"] or summary["comm_type"])
        phases_map.setdefault(pk, {}).setdefault(r["step_idx"], []).append(msg_obj)

        # Fallback edge aggregation from paths_summary if subflow CSV wasn't recorded
        if not m_sfs and r["paths_summary"]:
            entries = [e for e in r["paths_summary"].split(";") if e]
            total_c = sum(int(e.split("*")[1]) if "*" in e else 1 for e in entries) or 1
            for e in entries:
                pstr, cnt_s = (e.split("*", 1) + ["1"])[:2]
                cnt = int(cnt_s) if cnt_s.isdigit() else 1
                share_b = int(r["size_bytes"] * cnt / total_c)
                for u, v in _path_edges(pstr):
                    ea = edge_agg.get((u, v))
                    if ea is None:
                        ea = {"src": u, "dst": v, "bytes": 0, "flows": 0, "max_slowdown": 1.0, "fault_hit": False}
                        edge_agg[(u, v)] = ea
                    ea["bytes"] += share_b
                    ea["flows"] += cnt

    phases_list: list[dict[str, Any]] = []
    for (pidx, pop) in sorted(phases_map.keys()):
        steps_dict = phases_map[(pidx, pop)]
        steps_out = []
        for sidx in sorted(steps_dict.keys()):
            s_msgs = steps_dict[sidx]
            steps_out.append({
                "step_idx": sidx,
                "start_ns": min(m["start_ns"] for m in s_msgs),
                "end_ns": max(m["end_ns"] for m in s_msgs),
                "message_count": len(s_msgs),
                "total_bytes": sum(m["size_bytes"] for m in s_msgs),
                "messages": s_msgs,
            })
        phases_list.append({
            "phase_idx": pidx,
            "phase_op": pop,
            "steps": steps_out,
        })

    nccl_meta = _load_nccl_meta(ns3_dir, summary["algo"])

    return {
        "available": True,
        "collective": summary,
        "phases": phases_list,
        "messages": messages_list,
        "subflows": all_subflows,
        "link_usage": sorted(edge_agg.values(), key=lambda x: (-x["bytes"], x["src"], x["dst"])),
        "nccl_meta": nccl_meta,
    }


def get_flow_rate_series(
    ns3_dir: Path,
    *,
    src: int,
    dst: int,
    sport: int,
    start_ns: int,
    end_ns: int,
) -> list[dict[str, Any]]:
    """Slice DCQCN/HPCC rate changes for a single concrete QP from ``qp_rate.csv``."""
    rate_csv = ns3_dir / "output" / "qp_rate.csv"
    if not rate_csv.is_file():
        return []
    # Fast byte-substring prefilter before parsing CSV fields
    needle = f",{int(src)},{int(dst)},{int(sport)},".encode("ascii")
    t0 = max(0, int(start_ns) - 50_000)
    t1 = int(end_ns) + 50_000
    points: list[dict[str, Any]] = []
    with rate_csv.open("rb") as fh:
        for raw_line in fh:
            if needle not in raw_line:
                continue
            parts = raw_line.decode("ascii", errors="ignore").strip().split(",")
            if len(parts) < 7:
                continue
            try:
                ts = int(parts[0])
                if ts < t0 or ts > t1:
                    continue
                if int(parts[1]) != src or int(parts[2]) != dst or int(parts[3]) != sport:
                    continue
                rate_bps = int(parts[6])
                points.append({"time_ns": ts, "rate_gbps": round(rate_bps / 1e9, 3)})
            except ValueError:
                continue
    return points
