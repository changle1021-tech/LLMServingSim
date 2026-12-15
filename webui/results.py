"""Run artifacts inspection, CSV metric summarization, disk usage, and ns-3 plotting."""

from __future__ import annotations

import csv
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return sorted_vals[lo]
    frac = rank - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _stats(vals: list[float]) -> dict[str, float] | None:
    if not vals:
        return None
    s = sorted(vals)
    return {
        "count": len(s),
        "mean": sum(s) / len(s),
        "p50": _percentile(s, 50),
        "p90": _percentile(s, 90),
        "p99": _percentile(s, 99),
        "min": s[0],
        "max": s[-1],
    }


def summarize_run_csv(csv_path: Path) -> dict[str, Any] | None:
    """Compute TTFT / TPOT / ITL / latency summary statistics from simulator CSV."""
    if not csv_path.is_file():
        return None
    columns: dict[str, list[float]] = {}
    num_rows = 0
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                return None
            for row in reader:
                num_rows += 1
                for key, raw in row.items():
                    if key is None or raw is None or raw == "":
                        continue
                    try:
                        val = float(raw)
                        if math.isfinite(val):
                            columns.setdefault(key.strip(), []).append(val)
                    except ValueError:
                        continue
    except Exception:
        return None

    metrics: dict[str, Any] = {}
    for col, vals in columns.items():
        low = col.lower()
        if any(tok in low for tok in ("ttft", "tpot", "itl", "latency", "e2e", "queue", "prefill", "decode")):
            metrics[col] = _stats(vals)

    return {
        "num_requests": num_rows,
        "columns": list(columns.keys()),
        "metrics": metrics,
    }


_KV_INIT_RE = re.compile(r"•\s*Instance\s*\[(\d+)\]\s*:\s*(.+)")
_INST_HDR_RE = re.compile(r"─+\s*Instance\s*\[(\d+)\]\s*─+")
_KV_LINE_RE = re.compile(r"^([A-Za-z0-9 ()%/.\-]+?)\s*:\s*(.+)$")


def parse_stdout_summary(stdout_path: Path) -> dict[str, Any] | None:
    """Extract structured throughput, prefix cache, KV init, and per-instance metrics from stdout.log."""
    if not stdout_path.is_file():
        return None
    try:
        text = stdout_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    kv_init: list[dict[str, str]] = []
    throughput: dict[str, str] = {}
    prefix_cache: dict[str, str] = {}
    instances: dict[str, dict[str, str]] = {}
    wall_time: str | None = None
    peak_rss: str | None = None

    section = "init"
    cur_inst: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_kv = _KV_INIT_RE.search(line)
        if m_kv:
            kv_init.append({"instance": m_kv.group(1), "detail": m_kv.group(2).strip()})
            continue
        if line.startswith("Total simulation time:"):
            wall_time = line.split(":", 1)[1].strip()
            continue
        if line.startswith("monitor: peak RSS"):
            peak_rss = line.split("monitor:", 1)[1].strip()
            continue
        if "Throughput Results" in line:
            section = "throughput"
            continue
        if "Prefix Caching Results" in line:
            section = "prefix"
            continue
        m_inst = _INST_HDR_RE.search(line)
        if m_inst:
            section = "instance"
            cur_inst = m_inst.group(1)
            instances.setdefault(cur_inst, {})
            continue
        if line.startswith("Saving each request's information"):
            section = "done"
            continue

        m = _KV_LINE_RE.match(line)
        if not m:
            continue
        key, val = m.group(1).strip(), m.group(2).strip()
        if section == "throughput":
            if not key.startswith("Throughput per"):
                throughput[key] = val
        elif section == "prefix":
            prefix_cache[key] = val
        elif section == "instance" and cur_inst is not None:
            instances[cur_inst][key] = val

    if not throughput and not instances and wall_time is None:
        return None

    return {
        "wall_time": wall_time,
        "peak_rss": peak_rss,
        "kv_init": kv_init,
        "throughput": throughput,
        "prefix_cache": prefix_cache,
        "instances": instances,
    }


def list_run_files(run_dir: Path, ns3_dir: Path | None = None) -> list[dict[str, Any]]:
    """List files inside a run directory and (optionally) its retained ``ns3/`` outputs."""
    files: list[dict[str, Any]] = []
    if run_dir.is_dir():
        root = run_dir.resolve()
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = str(path.relative_to(root)).replace("\\", "/")
            files.append({
                "path": rel,
                "size_bytes": path.stat().st_size,
            })
    if ns3_dir is not None and ns3_dir.is_dir():
        nroot = ns3_dir.resolve()
        for path in sorted(nroot.rglob("*")):
            if not path.is_file():
                continue
            rel = "ns3/" + str(path.relative_to(nroot)).replace("\\", "/")
            files.append({
                "path": rel,
                "size_bytes": path.stat().st_size,
            })
    return files


def resolve_safe_run_file(
    run_dir: Path,
    rel_path: str,
    ns3_dir: Path | None = None,
) -> Path | None:
    """Resolve a relative file path inside ``run_dir`` or ``ns3_dir``, preventing traversal."""
    if rel_path.startswith("ns3/") and ns3_dir is not None and ns3_dir.is_dir():
        sub = rel_path[len("ns3/"):]
        nroot = ns3_dir.resolve()
        target = (nroot / sub).resolve()
        try:
            target.relative_to(nroot)
        except ValueError:
            return None
        return target if target.is_file() else None

    root = run_dir.resolve()
    target = (root / rel_path).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return None
    if not target.is_file():
        return None
    return target


def disk_usage_bytes(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    total = 0
    for path in directory.rglob("*"):
        if path.is_file():
            try:
                total += path.stat().st_size
            except OSError:
                pass
    return total


_PROGRESS_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")


def _build_dashboard_argv(
    repo_root: Path,
    run_dir: Path,
    run_id: str,
    title: str | None = None,
) -> tuple[list[str] | None, str | None]:
    script = repo_root / "scripts" / "ns3-dashboard.py"
    if not script.is_file():
        return None, "scripts/ns3-dashboard.py not found"
    run_inputs_dir = repo_root / "astra-sim" / "inputs" / "runs" / run_id
    ns3_dir = run_inputs_dir / "ns3"
    if not ns3_dir.is_dir():
        return None, (
            f"ns-3 output directory not found ({ns3_dir}); "
            "enable --keep-inputs or the HTML report toggle before running"
        )
    out_html = run_dir / "network_dashboard.html"
    argv = [
        sys.executable or "python3",
        "-u",
        str(script),
        str(run_inputs_dir),
        "--output",
        str(out_html),
    ]
    cluster_json = run_dir / "cluster.json"
    if cluster_json.is_file():
        argv.extend(["--cluster-config", str(cluster_json)])
    serving_csv = run_dir / "output.csv"
    if serving_csv.is_file():
        argv.extend(["--serving-csv", str(serving_csv)])
    if title:
        argv.extend(["--title", title])
    return argv, None


def stream_ns3_dashboard(
    repo_root: Path,
    run_dir: Path,
    run_id: str,
    title: str | None = None,
    force: bool = False,
):
    """Yield progress dicts ``{percent, stage, done, ok, report, error}``."""
    out_html = run_dir / "network_dashboard.html"
    if out_html.is_file() and not force:
        yield {"percent": 100.0, "stage": "已存在", "done": True, "ok": True, "report": "network_dashboard.html", "error": None}
        return

    argv, err = _build_dashboard_argv(repo_root, run_dir, run_id, title=title)
    if err or argv is None:
        yield {"percent": 0.0, "stage": "错误", "done": True, "ok": False, "report": None, "error": err}
        return

    yield {"percent": 0.0, "stage": "启动中", "done": False, "ok": True, "report": None, "error": None}
    proc = subprocess.Popen(
        argv,
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
    )
    buf = b""
    last_pct = 0.0
    tail_lines: list[str] = []
    assert proc.stdout is not None
    while True:
        chunk = proc.stdout.read(512)
        if not chunk:
            break
        buf += chunk
        while b"\r" in buf or b"\n" in buf:
            idx_r = buf.find(b"\r")
            idx_n = buf.find(b"\n")
            cands = [i for i in (idx_r, idx_n) if i >= 0]
            cut = min(cands)
            part = buf[:cut].decode("utf-8", errors="replace").strip()
            buf = buf[cut + 1:]
            if not part:
                continue
            tail_lines.append(part)
            if len(tail_lines) > 20:
                tail_lines.pop(0)
            m = _PROGRESS_PCT_RE.search(part)
            if m:
                pct = min(99.9, max(last_pct, float(m.group(1))))
                after = part[m.end():].strip()
                stage = after.split("  ")[0].strip() if after else ""
                last_pct = pct
                yield {"percent": round(pct, 1), "stage": stage, "done": False, "ok": True, "report": None, "error": None}

    rc = proc.wait()
    ok = rc == 0 and out_html.is_file()
    yield {
        "percent": 100.0 if ok else last_pct,
        "stage": "完成" if ok else "失败",
        "done": True,
        "ok": ok,
        "report": "network_dashboard.html" if ok else None,
        "error": None if ok else ("\n".join(tail_lines[-5:]) or f"exit code {rc}"),
    }


def generate_ns3_dashboard(
    repo_root: Path,
    run_dir: Path,
    run_id: str,
    title: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Invoke ``scripts/ns3-dashboard.py`` to build an interactive HTML report."""
    last: dict[str, Any] = {"ok": False, "report": None, "error": "no output"}
    for ev in stream_ns3_dashboard(repo_root, run_dir, run_id, title=title, force=force):
        last = ev
    return last


def generate_ns3_plots(repo_root: Path, run_dir: Path, run_id: str, force: bool = False) -> dict[str, Any]:
    """Generate the interactive ns-3 HTML dashboard report for a completed run."""
    return generate_ns3_dashboard(repo_root, run_dir, run_id, force=force)
