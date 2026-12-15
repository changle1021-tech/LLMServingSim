"""Simulation run manager: FIFO queue, configurable concurrency, SSE logs, cancellation."""

from __future__ import annotations

import json
import os
import queue
import shutil
import signal
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .command import build_serving_argv, runtime_python
from .results import parse_stdout_summary, stream_ns3_dashboard, summarize_run_csv
from .validate import expand_pd_ns3_topology

MAX_LOG_BYTES = 100 * 1024 * 1024  # 100 MiB per log stream


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime())


@dataclass
class RunRecord:
    run_id: str
    name: str
    status: str  # queued | running | succeeded | failed | cancelled
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    exit_code: int | None = None
    backend: str = "analytical"
    models: list[str] = field(default_factory=list)
    pid: int | None = None
    error: str | None = None
    argv: list[str] = field(default_factory=list)
    output_csv: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "name": self.name,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "exit_code": self.exit_code,
            "backend": self.backend,
            "models": self.models,
            "pid": self.pid,
            "error": self.error,
            "argv": self.argv,
            "output_csv": self.output_csv,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunRecord":
        return cls(
            run_id=data["run_id"],
            name=data.get("name", data["run_id"]),
            status=data.get("status", "failed"),
            created_at=data.get("created_at", ""),
            started_at=data.get("started_at"),
            finished_at=data.get("finished_at"),
            exit_code=data.get("exit_code"),
            backend=data.get("backend", "analytical"),
            models=data.get("models", []),
            pid=data.get("pid"),
            error=data.get("error"),
            argv=data.get("argv", []),
            output_csv=data.get("output_csv"),
        )


def _extract_failure_reason(rdir: Path, exit_code: int | None) -> str:
    """Extract a concise, human-readable failure reason from stderr.log / stdout.log."""
    patterns = (
        "RDMA retry count exceeded",
        "Error:",
        "Exception:",
        "AssertionError",
        "RuntimeError",
        "ValueError",
        "FileNotFoundError",
        "Segmentation fault",
        "Killed",
        "monitor:",
        "FATAL",
        "terminate called",
    )
    for fname in ("stderr.log", "stdout.log"):
        path = rdir / fname
        if not path.is_file():
            continue
        try:
            data = path.read_bytes()
            tail = data[-32768:].decode("utf-8", errors="replace")
            lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
        except OSError:
            continue
        for ln in reversed(lines):
            if any(p in ln for p in patterns):
                return ln[:300]
        if fname == "stderr.log" and lines:
            return lines[-1][:300]
    return f"Exited with code {exit_code}"


def _extract_models(cluster: dict[str, Any]) -> list[str]:
    models: set[str] = set()
    for node in cluster.get("nodes", []):
        if isinstance(node, dict):
            for inst in node.get("instances", []):
                if isinstance(inst, dict) and inst.get("model_name"):
                    models.add(str(inst["model_name"]))
    return sorted(models)


class RunManager:
    """Manages queued and running ``python -m serving`` subprocesses."""

    def __init__(self, repo_root: Path, runs_root: Path, max_concurrent: int = 8):
        self.repo_root = repo_root.resolve()
        self.runs_root = runs_root.resolve()
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self._max_concurrent = max(1, int(max_concurrent))

        self._lock = threading.RLock()
        self._records: dict[str, RunRecord] = {}
        self._procs: dict[str, subprocess.Popen] = {}
        self._html_progress: dict[str, dict[str, Any]] = {}
        self._queue: list[str] = []
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()

        self._load_existing_runs()
        self._dispatcher = threading.Thread(target=self._dispatch_loop, daemon=True)
        self._dispatcher.start()

    @property
    def max_concurrent(self) -> int:
        with self._lock:
            return self._max_concurrent

    def set_max_concurrent(self, value: int) -> int:
        val = max(1, min(64, int(value)))
        with self._lock:
            self._max_concurrent = val
        self._wake_event.set()
        return val

    def _load_existing_runs(self) -> None:
        for entry in sorted(self.runs_root.iterdir()):
            if not entry.is_dir() or entry.name == "saved":
                continue
            status_file = entry / "status.json"
            if not status_file.is_file():
                continue
            try:
                rec = RunRecord.from_dict(json.loads(status_file.read_text(encoding="utf-8")))
                # Any run left running/queued from a previous server lifetime is marked failed
                if rec.status in ("running", "queued"):
                    rec.status = "failed"
                    rec.error = "Server restarted before completion"
                    rec.finished_at = _now_iso()
                    self._persist_status(rec)
                self._records[rec.run_id] = rec
            except Exception:
                continue

    def run_dir(self, run_id: str) -> Path:
        safe = Path(run_id).name
        if safe != run_id or safe in ("", ".", "..", "saved"):
            raise ValueError(f"Invalid run_id: {run_id!r}")
        return self.runs_root / safe

    def _persist_status(self, rec: RunRecord) -> None:
        rdir = self.run_dir(rec.run_id)
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "status.json").write_text(
            json.dumps(rec.to_dict(), indent=2), encoding="utf-8"
        )

    def submit(self, spec: dict[str, Any]) -> RunRecord:
        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        short = uuid.uuid4().hex[:6]
        run_id = f"run_{ts}_{short}"
        rdir = self.run_dir(run_id)
        rdir.mkdir(parents=True, exist_ok=True)

        cluster = dict(spec.get("cluster") or {})
        fault = spec.get("fault") or {}
        cli = dict(spec.get("cli") or {})
        monitor = spec.get("monitor") or {}
        backend = str(cli.get("network_backend", "ns3"))
        if backend == "ns3":
            cluster.pop("collective_links", None)
            cluster = expand_pd_ns3_topology(cluster)
            if spec.get("ns3_html_report"):
                cli["keep_inputs"] = True
                ns3_block = dict(cluster.get("ns3") or {})
                ns3_cfg = dict(ns3_block.get("config") or {})
                ns3_cfg.setdefault("ENABLE_NETWORK_MONITOR", 1)
                ns3_cfg.setdefault("ENABLE_COMM_TRACE", 2)
                ns3_block["config"] = ns3_cfg
                ns3_block.setdefault("dump_routes", True)
                cluster["ns3"] = ns3_block
            ns3_cfg = (cluster.get("ns3") or {}).get("config") or {}
            for _flag_key in ("ENABLE_COMM_TRACE", "ENABLE_NETWORK_MONITOR"):
                _raw = ns3_cfg.get(_flag_key)
                try:
                    if _raw is not None and int(_raw) > 0:
                        cli["keep_inputs"] = True
                        break
                except (TypeError, ValueError):
                    pass
        effective_spec = dict(spec)
        effective_spec["cli"] = cli

        # Persist snapshots inside webui_runs/<run_id>/
        fault_path_arg: str | None = None
        if fault.get("mode") == "inline" and fault.get("config"):
            cluster.setdefault("ns3", {})["fault_injection"] = fault["config"]
        elif fault.get("mode") == "file" and fault.get("config"):
            fault_file = rdir / "fault.json"
            fault_file.write_text(json.dumps(fault["config"], indent=2), encoding="utf-8")
            fault_path_arg = str(fault_file)

        cluster_file = rdir / "cluster.json"
        cluster_file.write_text(json.dumps(cluster, indent=2), encoding="utf-8")
        (rdir / "spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")

        output_csv = str(rdir / "output.csv")
        monitor_enabled = bool(monitor.get("enabled", False))
        monitor_csv = str(rdir / "resources.csv") if monitor_enabled else None

        argv = build_serving_argv(
            effective_spec,
            cluster_config_path=str(cluster_file),
            fault_config_path=fault_path_arg,
            output_path=output_csv,
            run_id=run_id,
            python_executable=runtime_python(),
            wrap_monitor=monitor_enabled,
            monitor_output=monitor_csv,
        )
        (rdir / "cmd.txt").write_text(" ".join(argv) + "\n", encoding="utf-8")

        rec = RunRecord(
            run_id=run_id,
            name=str(spec.get("name") or run_id),
            status="queued",
            created_at=_now_iso(),
            backend=backend,
            models=_extract_models(cluster),
            argv=argv,
            output_csv=output_csv,
        )
        with self._lock:
            self._records[run_id] = rec
            self._persist_status(rec)
            self._queue.append(run_id)
        self._wake_event.set()
        return rec

    def _running_count_locked(self) -> int:
        return sum(1 for r in self._records.values() if r.status == "running")

    def _dispatch_loop(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.wait(timeout=0.5)
            self._wake_event.clear()
            while not self._stop_event.is_set():
                next_id: str | None = None
                with self._lock:
                    if self._queue and self._running_count_locked() < self._max_concurrent:
                        next_id = self._queue.pop(0)
                        rec = self._records.get(next_id)
                        if rec is None or rec.status != "queued":
                            next_id = None
                            continue
                        rec.status = "running"
                        rec.started_at = _now_iso()
                        self._persist_status(rec)
                if next_id is None:
                    break
                t = threading.Thread(target=self._execute_run, args=(next_id,), daemon=True)
                t.start()

    def _execute_run(self, run_id: str) -> None:
        rdir = self.run_dir(run_id)
        with self._lock:
            rec = self._records[run_id]
            argv = list(rec.argv)
        spec_path = rdir / "spec.json"
        timeout_s = None
        try:
            spec_data = json.loads(spec_path.read_text(encoding="utf-8"))
            timeout_s = (spec_data.get("monitor") or {}).get("timeout_s")
        except Exception:
            pass

        stdout_path = rdir / "stdout.log"
        stderr_path = rdir / "stderr.log"
        stdout_path.touch()
        stderr_path.touch()

        try:
            proc = subprocess.Popen(
                argv,
                cwd=str(self.repo_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
                bufsize=1,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except Exception as exc:
            with self._lock:
                rec.status = "failed"
                rec.error = f"Failed to start process: {exc}"
                rec.finished_at = _now_iso()
                self._persist_status(rec)
            self._wake_event.set()
            return

        with self._lock:
            rec.pid = proc.pid
            self._procs[run_id] = proc
            self._persist_status(rec)

        def _pump(stream, dest_path: Path) -> None:
            written = 0
            truncated = False
            with dest_path.open("a", encoding="utf-8") as fh:
                for line in stream:
                    if written < MAX_LOG_BYTES:
                        fh.write(line)
                        fh.flush()
                        written += len(line.encode("utf-8", errors="ignore"))
                    elif not truncated:
                        fh.write("\n[webui] Log truncated at 100 MiB limit.\n")
                        fh.flush()
                        truncated = True

        t_out = threading.Thread(target=_pump, args=(proc.stdout, stdout_path), daemon=True)
        t_err = threading.Thread(target=_pump, args=(proc.stderr, stderr_path), daemon=True)
        t_out.start()
        t_err.start()

        timed_out = False
        try:
            proc.wait(timeout=float(timeout_s) if timeout_s else None)
        except subprocess.TimeoutExpired:
            timed_out = True
            self._kill_process_group(proc)
            proc.wait(timeout=5)
        finally:
            t_out.join(timeout=2)
            t_err.join(timeout=2)

        with self._lock:
            self._procs.pop(run_id, None)
            rec.exit_code = proc.returncode
            rec.finished_at = _now_iso()
            if rec.status == "cancelled":
                pass
            elif timed_out:
                rec.status = "failed"
                rec.error = f"Timed out after {timeout_s}s"
            elif proc.returncode == 0:
                rec.status = "succeeded"
            else:
                rec.status = "failed"
                rec.error = _extract_failure_reason(rdir, proc.returncode)
            self._persist_status(rec)

        # Background warm-up of comm_trace SQLite index so opening the trace tab is instant
        if rec.status == "succeeded" and rec.backend == "ns3":
            ns3_dir = self.repo_root / "astra-sim" / "inputs" / "runs" / run_id / "ns3"
            if (ns3_dir / "output" / "comm_collectives.csv").is_file():
                def _prebuild_comm_trace(rd: Path = rdir, nd: Path = ns3_dir) -> None:
                    try:
                        from .comm_trace import ensure_comm_trace_db
                        ensure_comm_trace_db(rd, nd)
                    except Exception:
                        pass
                threading.Thread(target=_prebuild_comm_trace, daemon=True).start()

        # Auto-generate ns-3 interactive HTML dashboard if requested
        if (
            rec.status == "succeeded"
            and rec.backend == "ns3"
            and spec_path.is_file()
        ):
            try:
                spec_data = json.loads(spec_path.read_text(encoding="utf-8"))
                if spec_data.get("ns3_html_report"):
                    res = self.run_html_report(run_id, force=False)
                    with stdout_path.open("a", encoding="utf-8") as fh:
                        if res["ok"]:
                            fh.write(f"\n[webui] Generated ns-3 HTML report: {res['report']}\n")
                        else:
                            fh.write(f"\n[webui] Failed to generate ns-3 HTML report: {res.get('error')}\n")
            except Exception as exc:
                with stderr_path.open("a", encoding="utf-8") as fh:
                    fh.write(f"\n[webui] HTML report hook error: {exc}\n")

        self._wake_event.set()

    def stream_html_report(self, run_id: str, force: bool = False):
        """Stream HTML report generation progress and track live state in ``_html_progress``."""
        rdir = self.run_dir(run_id)
        with self._lock:
            rec = self._records.get(run_id)
            title = rec.name if rec else run_id
            existing = self._html_progress.get(run_id)
            if existing and existing.get("running"):
                already_running = True
            else:
                already_running = False
                self._html_progress[run_id] = {"running": True, "percent": 0.0, "stage": "启动中"}

        if already_running:
            # Follow the already-running background generator instead of spawning a duplicate
            while True:
                with self._lock:
                    st = dict(self._html_progress.get(run_id) or {})
                if not st.get("running"):
                    out_ok = (rdir / "network_dashboard.html").is_file()
                    yield {
                        "percent": 100.0 if out_ok else st.get("percent", 0.0),
                        "stage": "完成" if out_ok else "失败",
                        "done": True,
                        "ok": out_ok,
                        "report": "network_dashboard.html" if out_ok else None,
                        "error": st.get("error"),
                    }
                    return
                yield {
                    "percent": st.get("percent", 0.0),
                    "stage": st.get("stage", ""),
                    "done": False,
                    "ok": True,
                    "report": None,
                    "error": None,
                }
                time.sleep(0.5)

        try:
            for ev in stream_ns3_dashboard(self.repo_root, rdir, run_id, title=title, force=force):
                with self._lock:
                    self._html_progress[run_id] = {
                        "running": not ev.get("done", False),
                        "percent": ev.get("percent", 0.0),
                        "stage": ev.get("stage", ""),
                        "error": ev.get("error"),
                    }
                yield ev
        finally:
            with self._lock:
                st = self._html_progress.get(run_id)
                if st:
                    st["running"] = False

    def run_html_report(self, run_id: str, force: bool = False) -> dict[str, Any]:
        last: dict[str, Any] = {"ok": False, "report": None, "error": "no output"}
        for ev in self.stream_html_report(run_id, force=force):
            last = ev
        return last

    @staticmethod
    def _kill_process_group(proc: subprocess.Popen) -> None:
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except Exception:
            proc.terminate()
            return
        deadline = time.time() + 3.0
        while time.time() < deadline:
            if proc.poll() is not None:
                return
            time.sleep(0.1)
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def cancel(self, run_id: str) -> RunRecord | None:
        with self._lock:
            rec = self._records.get(run_id)
            if rec is None:
                return None
            if rec.status == "queued":
                if run_id in self._queue:
                    self._queue.remove(run_id)
                rec.status = "cancelled"
                rec.finished_at = _now_iso()
                self._persist_status(rec)
                return rec
            proc = self._procs.get(run_id)
            if rec.status == "running":
                rec.status = "cancelled"
                rec.finished_at = _now_iso()
                self._persist_status(rec)
        if proc is not None:
            self._kill_process_group(proc)
        self._wake_event.set()
        return rec

    def delete(self, run_id: str) -> bool:
        with self._lock:
            rec = self._records.get(run_id)
            if rec is None:
                return False
            if rec.status in ("running", "queued"):
                self.cancel(run_id)
            self._records.pop(run_id, None)
            self._html_progress.pop(run_id, None)
        rdir = self.run_dir(run_id)
        if rdir.exists():
            shutil.rmtree(rdir, ignore_errors=True)
        # Also remove retained ASTRA-Sim / ns-3 run directory (e.g. mix.tr, .et, CSVs)
        astra_runs_root = (self.repo_root / "astra-sim" / "inputs" / "runs").resolve()
        astra_run_dir = (astra_runs_root / Path(run_id).name).resolve()
        try:
            astra_run_dir.relative_to(astra_runs_root)
        except ValueError:
            pass
        else:
            if astra_run_dir != astra_runs_root and astra_run_dir.is_dir():
                shutil.rmtree(astra_run_dir, ignore_errors=True)
        return True

    def list_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            recs = sorted(
                self._records.values(),
                key=lambda r: r.created_at,
                reverse=True,
            )
            items = [r.to_dict() for r in recs]
        for item in items:
            rid = item["run_id"]
            try:
                rdir = self.run_dir(rid)
                item["has_html_report"] = (rdir / "network_dashboard.html").is_file()
                if item.get("status") == "failed" and (
                    not item.get("error") or str(item.get("error")).startswith("Exited with code")
                ):
                    item["error"] = _extract_failure_reason(rdir, item.get("exit_code"))
            except ValueError:
                item["has_html_report"] = False
            with self._lock:
                prog = self._html_progress.get(rid)
                item["html_report_progress"] = dict(prog) if prog and prog.get("running") else None
        return items

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._records.get(run_id)
            if rec is None:
                return None
            data = rec.to_dict()
        rdir = self.run_dir(run_id)
        spec_file = rdir / "spec.json"
        if spec_file.is_file():
            try:
                data["spec"] = json.loads(spec_file.read_text(encoding="utf-8"))
            except Exception:
                data["spec"] = None
        csv_file = rdir / "output.csv"
        if csv_file.is_file():
            data["summary"] = summarize_run_csv(csv_file)
        else:
            data["summary"] = None
        stdout_file = rdir / "stdout.log"
        data["stdout_summary"] = parse_stdout_summary(stdout_file)
        data["has_html_report"] = (rdir / "network_dashboard.html").is_file()
        if data.get("status") == "failed" and (
            not data.get("error") or str(data.get("error")).startswith("Exited with code")
        ):
            data["error"] = _extract_failure_reason(rdir, data.get("exit_code"))
        with self._lock:
            prog = self._html_progress.get(run_id)
            data["html_report_progress"] = dict(prog) if prog and prog.get("running") else None
        return data

    def stream_log(
        self,
        run_id: str,
        stream: str = "stdout",
        start_offset: int = 0,
    ) -> Iterator[tuple[int, str]]:
        """Yield ``(next_offset, line)`` pairs until the run terminates and EOF is reached."""
        rdir = self.run_dir(run_id)
        filename = "stderr.log" if stream == "stderr" else "stdout.log"
        log_path = rdir / filename
        offset = max(0, int(start_offset))

        while True:
            if log_path.is_file():
                with log_path.open("rb") as fh:
                    fh.seek(offset)
                    chunk = fh.read(65536)
                    if chunk:
                        offset += len(chunk)
                        text = chunk.decode("utf-8", errors="replace")
                        yield offset, text
                        continue
            with self._lock:
                rec = self._records.get(run_id)
                done = rec is None or rec.status not in ("queued", "running")
            if done:
                break
            time.sleep(0.25)

    def shutdown(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        with self._lock:
            procs = list(self._procs.values())
        for proc in procs:
            self._kill_process_group(proc)
