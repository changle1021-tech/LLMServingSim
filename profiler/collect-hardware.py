#!/usr/bin/env python3
"""One-command operator collection for a single GPU type.

Run from the repository root inside the vLLM environment
(``scripts/docker-vllm.sh``):

    python profiler/collect-hardware.py --hardware H100

What it does:

1. Measures the machine once (``python -m profiler hardware``) when at least
   two GPUs are visible and ``profiler/perf/<hw>/hardware.yaml`` is missing.
   This step is optional: failure or a single-GPU host only logs a warning.
2. Profiles every model in ``MODELS`` in priority order (DeepSeek first) with
   ``python -m profiler profile``. Each model runs in its own process group,
   so a crash, OOM or timeout is isolated: the leftovers are killed and the
   script moves on to the next model.
3. Writes per-model logs plus ``summary.json`` under
   ``outputs/profile_collect/<hw>/<timestamp>/`` and exits non-zero when any
   model failed.

The profiler itself resumes by default, so re-running the script after a
failure continues where each model stopped.

Examples:

    python profiler/collect-hardware.py --hardware H100 --list
    python profiler/collect-hardware.py --hardware H100 --dry-run
    python profiler/collect-hardware.py --hardware H100 --only deepseek
    python profiler/collect-hardware.py --hardware A100 --exclude Kimi,MiniMax \\
        --timeout-hours 8 -- --gpu-memory-utilization 0.85

Anything after ``--`` is appended to every ``profile`` command (it wins over
the per-model defaults).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Priority order: earlier entries run first. DeepSeek models lead, ordered from
# the full checkpoint to the reduced diagnostic one. Per-model flags mirror
# profiler/profile-all.sh (MoE experts shard by EP, so big MoE models only need
# tp1; dense models get tp1,2).
@dataclass(frozen=True)
class ModelJob:
    model: str
    extra: tuple[str, ...] = ()


MODELS: tuple[ModelJob, ...] = (
    # --- DeepSeek first ------------------------------------------------------
    ModelJob("deepseek-ai/DeepSeek-V3.2-Exp", ("--tp", "1")),
    ModelJob("deepseek-ai/DeepSeek-V4.1-Flash-1017", ("--tp", "1")),
    ModelJob("deepseek-ai/DeepSeek-V3.2-Exp-16L64E", ("--tp", "1")),
    # --- Other large MoE / hybrid models ------------------------------------
    ModelJob("zai-org/GLM-5", ("--tp", "1")),
    ModelJob("zai-org/GLM-5.3-Flash", ("--tp", "1")),
    ModelJob("moonshotai/Kimi-K3", ("--tp", "1", "--skip-skew")),
    ModelJob("MiniMaxAI/MiniMax-M3", ("--tp", "1", "--block-size", "128")),
    # --- Dense and small MoE models -----------------------------------------
    ModelJob("Qwen/Qwen3-30B-A3B-Instruct-2507", ("--tp", "1,2")),
    ModelJob("Qwen/Qwen3-32B", ("--tp", "1,2")),
    ModelJob("Qwen/Qwen3.8-27B", ("--tp", "1,2")),
    ModelJob("meta-llama/Llama-3.1-8B", ("--tp", "1,2")),
    ModelJob("meta-llama/Llama-3.1-70B", ("--tp", "1,2")),
    ModelJob("mistralai/Mixtral-8x7B-v0.1", ("--tp", "1,2")),
    ModelJob("microsoft/Phi-mini-MoE-instruct", ("--tp", "1,2")),
)

# Shared sweep settings (same defaults as profile-all.sh).
DEFAULT_COMMON = (
    "--max-num-batched-tokens", "2048",
    "--max-num-seqs", "256",
    "--attention-max-kv", "16384",
    "--attention-chunk-factor", "2.0",
    "--attention-kv-factor", "2.0",
    "--measurement-iterations", "3",
    "--moe-grid-factor", "2.0",
)


@dataclass
class Result:
    model: str
    status: str = "pending"  # ok | failed | timeout | skipped
    attempts: int = 0
    seconds: float = 0.0
    returncode: int | None = None
    log: str = ""
    note: str = ""
    cmd: list[str] = field(default_factory=list)


def log(msg: str) -> None:
    print(f"[collect {datetime.now():%H:%M:%S}] {msg}", flush=True)


def count_gpus() -> int:
    """GPU count visible to a child process (honours CUDA_VISIBLE_DEVICES)."""
    try:
        out = subprocess.run(
            [sys.executable, "-c", "import torch;print(torch.cuda.device_count())"],
            capture_output=True, text=True, timeout=120, cwd=REPO_ROOT,
        )
        if out.returncode == 0 and out.stdout.strip().isdigit():
            return int(out.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
        if out.returncode == 0:
            return sum(1 for line in out.stdout.splitlines() if line.startswith("GPU "))
    except (OSError, subprocess.TimeoutExpired):
        pass
    return 0


def vllm_importable() -> bool:
    out = subprocess.run([sys.executable, "-c", "import vllm"], capture_output=True, cwd=REPO_ROOT)
    return out.returncode == 0


def kill_group(proc: subprocess.Popen) -> None:
    """Terminate the profiler and every vLLM worker it spawned."""
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    for sig, grace in ((signal.SIGTERM, 20), (signal.SIGKILL, 5)):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        deadline = time.time() + grace
        while time.time() < deadline:
            if proc.poll() is not None:
                try:
                    os.killpg(pgid, 0)
                except ProcessLookupError:
                    return
            time.sleep(0.5)


def run_logged(cmd: list[str], log_path: Path, timeout_s: float | None) -> tuple[int | None, bool]:
    """Run ``cmd``, tee output to console and ``log_path``.

    Returns ``(returncode, timed_out)``. Starts a new session so the whole
    process tree can be killed on timeout or Ctrl-C.
    """
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    deadline = time.time() + timeout_s if timeout_s else None
    with log_path.open("ab") as fh:
        fh.write(("$ " + " ".join(cmd) + "\n").encode())
        proc = subprocess.Popen(
            cmd, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
        timed_out = False

        import threading

        def pump() -> None:
            assert proc.stdout is not None
            for chunk in iter(lambda: proc.stdout.read1(65536), b""):  # type: ignore[attr-defined]
                fh.write(chunk)
                fh.flush()
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()

        t = threading.Thread(target=pump, daemon=True)
        t.start()
        try:
            while proc.poll() is None:
                if deadline and time.time() > deadline:
                    timed_out = True
                    kill_group(proc)
                    break
                time.sleep(1.0)
        except KeyboardInterrupt:
            kill_group(proc)
            t.join(timeout=5)
            raise
        # Sweep stragglers (e.g. orphaned vLLM workers) even after a normal exit.
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        t.join(timeout=10)
        return proc.returncode, timed_out


def bundle_written(perf_root: Path, hardware: str, model: str) -> bool:
    base = perf_root / hardware / model
    return base.is_dir() and any(base.glob("*/meta.yaml"))


def build_cmd(job: ModelJob, hardware: str, common: list[str], passthrough: list[str],
              tp: str | None, out_root: str | None, force: bool) -> list[str]:
    cmd = [sys.executable, "-m", "profiler", "profile", job.model, "--hardware", hardware]
    cmd += common
    extra = list(job.extra)
    if tp is not None:  # user-wide TP override replaces the per-model one
        for i, tok in enumerate(extra):
            if tok == "--tp":
                del extra[i:i + 2]
                break
        extra += ["--tp", tp]
    cmd += extra
    if out_root:
        cmd += ["--out-root", out_root]
    if force:
        cmd.append("--force")
    cmd += passthrough  # last: wins over everything above
    return cmd


def select_jobs(only: list[str], exclude: list[str]) -> list[ModelJob]:
    def match(job: ModelJob, pats: list[str]) -> bool:
        return any(p.lower() in job.model.lower() for p in pats)

    jobs = [j for j in MODELS if not only or match(j, only)]
    return [j for j in jobs if not (exclude and match(j, exclude))]


def collect_hardware(args: argparse.Namespace, run_dir: Path, perf_root: Path) -> Result:
    res = Result("<hardware>")
    hw_file = perf_root / args.hardware / "hardware.yaml"
    if args.skip_hardware:
        res.status, res.note = "skipped", "--skip-hardware"
        return res
    if hw_file.exists() and not args.remeasure_hardware:
        res.status, res.note = "skipped", f"{hw_file} exists"
        return res
    gpus = args.gpu_count
    if gpus < 2:
        res.status = "skipped"
        res.note = (f"only {gpus} GPU visible; NCCL link fit needs 2. "
                    "Set link_bw/link_latency in the cluster config or rerun on 2 GPUs")
        return res
    cmd = [sys.executable, "-m", "profiler", "hardware", "--hardware", args.hardware,
           "--npus", "2", "--out", str(perf_root)]
    res.cmd = cmd
    res.log = str(run_dir / "hardware.log")
    log("=== hardware characterisation ===")
    if args.dry_run:
        log("DRY RUN: " + " ".join(cmd))
        res.status = "skipped"
        return res
    start = time.time()
    rc, timed_out = run_logged(cmd, run_dir / "hardware.log", 1800)
    res.seconds, res.returncode = time.time() - start, rc
    res.status = "timeout" if timed_out else ("ok" if rc == 0 else "failed")
    return res


def main() -> int:
    argv = sys.argv[1:]
    passthrough: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, passthrough = argv[:i], argv[i + 1:]

    ap = argparse.ArgumentParser(
        description="Collect the operator profile of every supported model on one GPU type, "
                    "skipping to the next model whenever one fails (DeepSeek first).",
        epilog="Arguments after `--` are appended to every `profiler profile` command.",
    )
    ap.add_argument("--hardware", help="Hardware label; output goes to profiler/perf/<hardware>/")
    ap.add_argument("--only", default="", help="Comma-separated substrings; run only matching models")
    ap.add_argument("--exclude", default="", help="Comma-separated substrings; skip matching models")
    ap.add_argument("--tp", default=None, help="Override --tp for every model (e.g. 1,2,4,8)")
    ap.add_argument("--out-root", default=None, help="Profile output root (default profiler/perf)")
    ap.add_argument("--force", action="store_true", help="Pass --force: discard resume state")
    ap.add_argument("--retries", type=int, default=0,
                    help="Extra attempts per failing model before moving on (default 0; resume makes retries cheap)")
    ap.add_argument("--timeout-hours", type=float, default=0,
                    help="Per-model wall-clock limit, 0 = unlimited. A timeout counts as a failure")
    ap.add_argument("--skip-hardware", action="store_true", help="Do not run the hardware/NCCL measurement")
    ap.add_argument("--remeasure-hardware", action="store_true", help="Run hardware step even if hardware.yaml exists")
    ap.add_argument("--list", action="store_true", help="Print the model priority list and exit")
    ap.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    ap.add_argument("--log-dir", default=None, help="Log directory (default outputs/profile_collect/<hw>/<timestamp>)")
    args = ap.parse_args(argv)

    only = [s.strip() for s in args.only.split(",") if s.strip()]
    exclude = [s.strip() for s in args.exclude.split(",") if s.strip()]
    jobs = select_jobs(only, exclude)

    if args.list:
        for n, j in enumerate(jobs, 1):
            print(f"{n:2d}. {j.model:45s} {' '.join(j.extra)}")
        return 0
    if not args.hardware:
        ap.error("--hardware is required")
    if not jobs:
        ap.error("no model matches --only/--exclude")

    perf_root = Path(args.out_root or "profiler/perf")
    if not perf_root.is_absolute():
        perf_root = REPO_ROOT / perf_root
    run_dir = Path(args.log_dir) if args.log_dir else \
        REPO_ROOT / "outputs" / "profile_collect" / args.hardware / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = run_dir.resolve()

    if not args.dry_run:
        if not vllm_importable():
            log("ERROR: `import vllm` failed. Run inside the vLLM container (scripts/docker-vllm.sh).")
            return 2
        args.gpu_count = count_gpus()
        if args.gpu_count < 1:
            log("ERROR: no CUDA GPU visible.")
            return 2
        run_dir.mkdir(parents=True, exist_ok=True)
        log(f"GPUs visible: {args.gpu_count}; logs: {run_dir}")
    else:
        args.gpu_count = 2

    timeout_s = args.timeout_hours * 3600 if args.timeout_hours > 0 else None
    common = list(DEFAULT_COMMON)
    results: list[Result] = []
    started = time.time()

    def write_summary() -> None:
        if args.dry_run:
            return
        data = {
            "hardware": args.hardware,
            "started": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
            "elapsed_s": round(time.time() - started),
            "results": [r.__dict__ for r in results],
        }
        (run_dir / "summary.json").write_text(json.dumps(data, indent=2))

    try:
        hw = collect_hardware(args, run_dir, perf_root)
        if hw.status == "skipped":
            log(f"hardware step skipped: {hw.note}")
        elif hw.status != "ok":
            log(f"WARNING: hardware step {hw.status} (rc={hw.returncode}); continuing with models")
        results.append(hw)

        for idx, job in enumerate(jobs, 1):
            res = Result(job.model)
            results.append(res)
            log(f"=== [{idx}/{len(jobs)}] {job.model} ===")
            cmd = build_cmd(job, args.hardware, common, passthrough, args.tp, args.out_root, args.force)
            res.cmd = cmd
            if args.dry_run:
                log("DRY RUN: " + " ".join(cmd))
                res.status = "skipped"
                continue
            log_path = run_dir / (job.model.replace("/", "__") + ".log")
            res.log = str(log_path)
            for attempt in range(1, args.retries + 2):
                res.attempts = attempt
                t0 = time.time()
                rc, timed_out = run_logged(cmd, log_path, timeout_s)
                res.seconds += time.time() - t0
                res.returncode = rc
                if timed_out:
                    res.status, res.note = "timeout", f"exceeded {args.timeout_hours}h"
                elif rc == 0:
                    if bundle_written(perf_root, args.hardware, job.model):
                        res.status, res.note = "ok", ""
                    else:
                        res.status, res.note = "failed", "exit 0 but no meta.yaml under the output bundle"
                else:
                    res.status, res.note = "failed", f"exit code {rc}"
                if res.status == "ok":
                    break
                if attempt <= args.retries:
                    log(f"{job.model}: {res.status} ({res.note}); retry {attempt}/{args.retries} (resumes)")
                    time.sleep(10)  # let the driver release GPU memory
            if res.status == "ok":
                log(f"OK    {job.model} ({res.seconds / 60:.1f} min)")
            else:
                log(f"FAIL  {job.model}: {res.status} - {res.note}. See {log_path}. Moving on to the next model.")
                time.sleep(10)
            write_summary()
    except KeyboardInterrupt:
        log("Interrupted; writing partial summary.")
        write_summary()
        return 130

    write_summary()
    if args.dry_run:
        return 0

    ok = [r for r in results[1:] if r.status == "ok"]
    bad = [r for r in results[1:] if r.status not in ("ok", "skipped")]
    log("==================== SUMMARY ====================")
    for r in results:
        log(f"{r.status.upper():8s} {r.model:45s} {r.seconds / 60:7.1f} min  {r.note}")
    log(f"{len(ok)} ok, {len(bad)} failed, total {(time.time() - started) / 3600:.2f} h; "
        f"summary: {run_dir / 'summary.json'}")
    if bad:
        log("Failed: " + ", ".join(r.model for r in bad) + "  (re-run to resume them)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
