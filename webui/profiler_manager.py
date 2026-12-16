"""Profiler inventory, command builder, remote SSH probe, archive I/O, and job manager."""

from __future__ import annotations

import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid
import zipfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import yaml

from .meta import _extract_npu_mem_defaults, list_models
from .runner import runtime_python

_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_HW_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_SSH_TARGET_RE = re.compile(r"^[A-Za-z0-9_@.-]{1,128}$")

CPU_ONLY_CMDS = {"refit-skew", "plan-skew"}
VALID_CMDS = {"profile", "slice", "coverage", "hardware", "refit-skew", "plan-skew"}
VALID_SLICE_GROUPS = {
    "dense",
    "per_sequence",
    "attention",
    "linear_attention",
    "linear_attention_spec",
    "moe",
    "mtp",
}
VALID_EXEC_MODES = {"local", "docker", "nerdctl", "ssh"}
DEFAULT_VLLM_DOCKER_IMAGE = "vllm/vllm-openai:v0.35.0"
KNOWN_CATEGORIES = (
    "dense",
    "per_sequence",
    "attention",
    "linear_attention",
    "linear_attention_spec",
    "moe",
    "mtp",
    "skew",
    "skew_fit",
)


def _now_iso() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z")


def _sanitize_spec_for_disk(spec: dict[str, Any]) -> dict[str, Any]:
    """Strip sensitive ephemeral secrets (e.g. HF_TOKEN, SSH password) before persisting."""
    out = json.loads(json.dumps(spec))
    exec_cfg = out.get("exec")
    if isinstance(exec_cfg, dict):
        if "hf_token" in exec_cfg:
            exec_cfg["hf_token"] = ""
        if "ssh_password" in exec_cfg:
            exec_cfg["ssh_password"] = ""
    return out


def list_local_ssh_keys() -> list[str]:
    """List candidate private key paths under ``~/.ssh/``."""
    ssh_dir = Path.home() / ".ssh"
    if not ssh_dir.is_dir():
        return []
    skip_exact = {"config", "known_hosts", "known_hosts.old", "authorized_keys", "authorized_keys2", "environment"}
    skip_suffixes = (".pub", ".bak", ".old", ".crlf-backup", ".tmp")
    keys: list[str] = []
    try:
        for item in sorted(ssh_dir.iterdir()):
            if not item.is_file():
                continue
            name = item.name
            if name in skip_exact or name.endswith(skip_suffixes):
                continue
            keys.append(f"~/.ssh/{name}")
    except OSError:
        pass
    return keys


def parse_local_ssh_config() -> list[dict[str, Any]]:
    """Parse non-wildcard Host blocks from ``~/.ssh/config``."""
    cfg_path = Path.home() / ".ssh" / "config"
    if not cfg_path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    cur_hosts: list[str] = []
    cur_props: dict[str, str] = {}

    def _flush() -> None:
        for h in cur_hosts:
            if not h or "*" in h or "?" in h or h.startswith("!"):
                continue
            user = cur_props.get("user", "")
            hostname = cur_props.get("hostname", "")
            port_s = cur_props.get("port", "22")
            try:
                port = max(1, min(65535, int(port_s)))
            except ValueError:
                port = 22
            identity = cur_props.get("identityfile", "")
            target_display = f"{user}@{hostname}" if (user and hostname) else (hostname or h)
            entries.append({
                "label": f"{h} [~/.ssh/config]",
                "ssh_target": h,
                "ssh_host_hint": target_display,
                "ssh_port": port,
                "ssh_key": identity,
                "remote_repo": "",
                "remote_docker": True,
                "docker_image": DEFAULT_VLLM_DOCKER_IMAGE,
                "gpu_devices": "0",
                "source": "ssh_config",
            })

    try:
        for raw_line in cfg_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if "#" in line:
                line = line.split("#", 1)[0].strip()
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            key, val = parts[0].lower(), parts[1].strip().strip('"')
            if key == "host":
                _flush()
                cur_hosts = val.split()
                cur_props = {}
            elif cur_hosts and key in ("hostname", "user", "port", "identityfile"):
                if key not in cur_props:
                    cur_props[key] = val
        _flush()
    except OSError:
        return []
    return entries


@contextmanager
def _ssh_password_env(password: str) -> Iterator[dict[str, str]]:
    """Provide non-interactive SSH password auth via ``SSH_ASKPASS`` without leaking to argv."""
    if not password:
        yield {}
        return
    fd, script_path = tempfile.mkstemp(prefix="webui_askpass_", suffix=".sh")
    try:
        os.chmod(script_path, 0o700)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write("#!/bin/sh\nprintf '%s\\n' \"$WEBUI_SSH_PASS\"\n")
        yield {
            "SSH_ASKPASS": script_path,
            "SSH_ASKPASS_REQUIRE": "force",
            "DISPLAY": os.environ.get("DISPLAY") or ":0",
            "WEBUI_SSH_PASS": password,
        }
    finally:
        try:
            os.unlink(script_path)
        except OSError:
            pass


def detect_local_environment() -> dict[str, Any]:
    """Probe whether this host has NVIDIA GPUs and Docker available."""
    gpus: list[str] = []
    has_gpu = False
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                ["nvidia-smi", "-L"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if res.returncode == 0:
                gpus = [ln.strip() for ln in res.stdout.splitlines() if ln.strip().startswith("GPU ")]
                has_gpu = len(gpus) > 0
        except Exception:
            pass

    has_docker = False
    docker_version = ""
    if shutil.which("docker"):
        try:
            res = subprocess.run(
                ["docker", "--version"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if res.returncode == 0:
                has_docker = True
                docker_version = res.stdout.strip()
        except Exception:
            pass

    return {
        "has_gpu": has_gpu,
        "gpus": gpus,
        "has_docker": has_docker,
        "docker_version": docker_version,
        "has_ssh": bool(shutil.which("ssh")),
        "has_rsync": bool(shutil.which("rsync")),
        "ssh_keys": list_local_ssh_keys(),
    }


def _declared_arch_model_types(repo_root: Path) -> set[str]:
    models_dir = repo_root / "profiler" / "models"
    types: set[str] = set()
    if not models_dir.is_dir():
        return types
    for yml in models_dir.glob("*.yaml"):
        types.add(yml.stem)
        try:
            data = yaml.safe_load(yml.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("model_types"), list):
                for mt in data["model_types"]:
                    if isinstance(mt, str) and mt.strip():
                        types.add(mt.strip())
        except Exception:
            pass
    return types


def _read_meta_header(meta_path: Path) -> dict[str, Any]:
    """Read only top-level scalar metadata from ``meta.yaml`` (avoids parsing 50k-line tables)."""
    out: dict[str, Any] = {}
    if not meta_path.is_file():
        return out
    wanted = {"synthetic", "note", "gpu", "vllm_version", "profiled_at"}
    try:
        with meta_path.open("r", encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh):
                if idx >= 80:
                    break
                if not line or line[0] in (" ", "\t", "#", "-"):
                    continue
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                k = k.strip()
                if k not in wanted:
                    continue
                v = v.strip().strip("'\"")
                if k == "synthetic":
                    out[k] = v.lower() == "true"
                else:
                    out[k] = v
                if len(out) == len(wanted):
                    break
    except Exception:
        pass
    return out


def _scan_variant_bundle(hw_name: str, model_id: str, var_dir: Path) -> dict[str, Any]:
    meta = _read_meta_header(var_dir / "meta.yaml")

    tp_degrees: list[int] = []
    categories_set: set[str] = set()
    has_skew_csv = False
    total_bytes = 0

    for item in sorted(var_dir.iterdir()):
        if item.is_file():
            try:
                total_bytes += item.stat().st_size
            except OSError:
                pass
        elif item.is_dir() and item.name.startswith("tp") and item.name[2:].isdigit():
            tp_degrees.append(int(item.name[2:]))
            for f in item.rglob("*"):
                if f.is_file():
                    try:
                        total_bytes += f.stat().st_size
                    except OSError:
                        pass
            for cat in KNOWN_CATEGORIES:
                if (item / f"{cat}.csv").is_file():
                    categories_set.add(cat)
            if (item / "skew.csv").is_file():
                has_skew_csv = True

    tp_degrees.sort()
    categories = [c for c in KNOWN_CATEGORIES if c in categories_set]
    return {
        "hardware": hw_name,
        "model": model_id,
        "variant": var_dir.name,
        "tp_degrees": tp_degrees,
        "categories": categories,
        "has_skew_csv": has_skew_csv,
        "synthetic": bool(meta.get("synthetic", False)),
        "note": str(meta.get("note") or ""),
        "gpu": str(meta.get("gpu") or ""),
        "vllm_version": str(meta.get("vllm_version") or ""),
        "profiled_at": str(meta.get("profiled_at") or ""),
        "size_bytes": total_bytes,
    }


def build_profiler_inventory(repo_root: Path) -> dict[str, Any]:
    """Scan ``profiler/perf/``, ``configs/model/``, and ``profiler/models/`` for the WebUI."""
    repo_root = Path(repo_root).resolve()
    perf_dir = repo_root / "profiler" / "perf"
    supported_types = _declared_arch_model_types(repo_root)

    models_raw = list_models(repo_root)
    models: list[dict[str, Any]] = []
    for m in models_raw:
        mt = str(m.get("model_type") or "")
        # Also check base model_type without _text suffix
        has_arch = (mt in supported_types) or (mt.removesuffix("_text") in supported_types)
        models.append({
            **m,
            "has_architecture_yaml": has_arch,
        })

    hardware_cards: list[dict[str, Any]] = []
    bundles: list[dict[str, Any]] = []

    if perf_dir.is_dir():
        for hw_dir in sorted(p for p in perf_dir.iterdir() if p.is_dir()):
            hw_name = hw_dir.name
            hw_yaml_path = hw_dir / "hardware.yaml"
            has_hw_yaml = hw_yaml_path.is_file()
            npu_mem: dict[str, Any] = {}
            interconnect_bw = None
            if has_hw_yaml:
                try:
                    loaded = yaml.safe_load(hw_yaml_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        npu_mem = _extract_npu_mem_defaults(loaded)
                        defs = loaded.get("defaults") or {}
                        lbw = defs.get("link_bw")
                        if isinstance(lbw, dict):
                            interconnect_bw = lbw.get("value")
                        elif lbw is not None:
                            interconnect_bw = lbw
                except Exception:
                    pass

            hw_bundles: list[dict[str, Any]] = []
            for org_dir in sorted(p for p in hw_dir.iterdir() if p.is_dir()):
                for model_dir in sorted(p for p in org_dir.iterdir() if p.is_dir()):
                    model_id = f"{org_dir.name}/{model_dir.name}"
                    for var_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
                        if (var_dir / "meta.yaml").is_file() or any(var_dir.glob("tp*")):
                            b = _scan_variant_bundle(hw_name, model_id, var_dir)
                            hw_bundles.append(b)
                            bundles.append(b)

            measured_models = len({b["model"] for b in hw_bundles if not b["synthetic"]})
            synthetic_models = len({b["model"] for b in hw_bundles if b["synthetic"]})
            hardware_cards.append({
                "name": hw_name,
                "has_hardware_yaml": has_hw_yaml,
                "npu_mem": npu_mem,
                "interconnect_bw": interconnect_bw,
                "total_models": len({b["model"] for b in hw_bundles}),
                "measured_models": measured_models,
                "synthetic_models": synthetic_models,
                "total_bytes": sum(b["size_bytes"] for b in hw_bundles),
            })

    return {
        "env": detect_local_environment(),
        "hardware_cards": hardware_cards,
        "models": models,
        "bundles": bundles,
    }


def build_profiler_command(spec: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    """Validate a profiler job spec and build local / docker / ssh command vectors."""
    repo_root = Path(repo_root).resolve()
    errors: list[str] = []

    cmd = str(spec.get("cmd") or "profile").strip()
    if cmd not in VALID_CMDS:
        errors.append(f"不支持的采集子命令：{cmd}")

    hardware = str(spec.get("hardware") or "").strip()
    if not hardware or not _HW_NAME_RE.match(hardware):
        errors.append("硬件标识（hardware）必填，且仅允许字母、数字、下划线、点或短横线")

    model = str(spec.get("model") or "").strip()
    if cmd != "hardware" and not model:
        errors.append("必须选择或填写目标模型（model）")

    # Build base `python -m profiler ...` argument list (without python binary)
    prof_args: list[str] = ["-m", "profiler", cmd]
    if cmd != "hardware" and model:
        prof_args.append(model)
    if hardware:
        prof_args.extend(["--hardware", hardware])

    if cmd == "hardware":
        npus = int(spec.get("hw_npus") or 2)
        if npus < 1:
            errors.append("硬件互联测量卡数（--npus）必须 >= 1")
        prof_args.extend(["--npus", str(npus)])
    elif cmd == "refit-skew":
        if spec.get("variant"):
            prof_args.extend(["--variant", str(spec["variant"]).strip()])
        tp_raw = str(spec.get("tp") or "").strip()
        if tp_raw:
            prof_args.extend(["--tp", tp_raw])
    else:
        # profile, slice, coverage, plan-skew
        if cmd == "slice":
            tp_ref = spec.get("tp_refresh")
            group = str(spec.get("group") or "").strip()
            if not tp_ref or int(tp_ref) < 1:
                errors.append("增量补采（slice）必须指定正整数 --tp-refresh")
            else:
                prof_args.extend(["--tp-refresh", str(int(tp_ref))])
            if group not in VALID_SLICE_GROUPS:
                errors.append(f"增量补采 --group 必须是 {sorted(VALID_SLICE_GROUPS)} 之一")
            else:
                prof_args.extend(["--group", group])

        tp_raw = str(spec.get("tp") or "1").strip()
        if tp_raw:
            parts = [p.strip() for p in tp_raw.split(",") if p.strip()]
            if not parts or any(not p.isdigit() or int(p) < 1 for p in parts):
                errors.append("--tp 必须是逗号分隔的正整数列表，例如 1,2,8")
            elif cmd == "profile" and "1" not in parts and not spec.get("only_skew"):
                errors.append("全量采集（profile）的 --tp 列表必须包含 1（例如 1,2,8）")
            prof_args.extend(["--tp", ",".join(parts)])

        if spec.get("variant"):
            prof_args.extend(["--variant", str(spec["variant"]).strip()])
        if spec.get("dp_degrees") and cmd in ("profile", "slice"):
            prof_args.extend(["--dp", str(spec["dp_degrees"]).strip()])
        if spec.get("ep_degrees") and cmd in ("profile", "slice"):
            prof_args.extend(["--ep", str(spec["ep_degrees"]).strip()])
        if spec.get("max_model_len"):
            prof_args.extend(["--max-model-len", str(int(spec["max_model_len"]))])
        if spec.get("max_num_batched_tokens"):
            prof_args.extend(["--max-num-batched-tokens", str(int(spec["max_num_batched_tokens"]))])
        if spec.get("max_num_seqs"):
            prof_args.extend(["--max-num-seqs", str(int(spec["max_num_seqs"]))])
        if spec.get("block_size"):
            prof_args.extend(["--block-size", str(int(spec["block_size"]))])
        if spec.get("gpu_memory_utilization"):
            prof_args.extend(["--gpu-memory-utilization", str(float(spec["gpu_memory_utilization"]))])
        if spec.get("profile_mtp"):
            prof_args.append("--profile-mtp")
        for ov in spec.get("hf_overrides") or []:
            ov_s = str(ov).strip()
            if ov_s:
                prof_args.extend(["--hf-override", ov_s])

    log_level = str(spec.get("log_level") or "INFO").strip().upper()
    if log_level in ("DEBUG", "INFO", "WARNING", "ERROR") and log_level != "INFO":
        prof_args.extend(["--log-level", log_level])

    requires_gpu = cmd not in CPU_ONLY_CMDS

    # Execution wrapper
    exec_cfg = spec.get("exec") or {}
    exec_mode = str(exec_cfg.get("mode") or "local").strip()
    if exec_mode not in VALID_EXEC_MODES:
        errors.append(f"不支持的执行方式：{exec_mode}")

    py_cmd_display = "python " + " ".join(shlex.quote(a) for a in prof_args)
    exec_argv: list[str] = []
    display_shell = py_cmd_display
    rsync_argv: list[str] | None = None
    display_rsync = ""

    if exec_mode == "local":
        exec_argv = [runtime_python(), *prof_args]
        gpu_dev = str(exec_cfg.get("gpu_devices") or "").strip()
        prefix = f"CUDA_VISIBLE_DEVICES={shlex.quote(gpu_dev)} " if (gpu_dev and requires_gpu) else ""
        display_shell = prefix + " ".join(shlex.quote(a) for a in exec_argv)

    elif exec_mode in ("docker", "nerdctl"):
        runtime_bin = "nerdctl" if exec_mode == "nerdctl" else "docker"
        image = str(exec_cfg.get("docker_image") or DEFAULT_VLLM_DOCKER_IMAGE).strip()
        gpu_spec = str(exec_cfg.get("gpu_devices") or "0").strip()
        gpus_flag = f"device={gpu_spec}" if (gpu_spec and not gpu_spec.startswith("device=") and gpu_spec != "all") else (gpu_spec or "all")
        docker_argv = [
            runtime_bin, "run", "--rm", "--ipc=host",
        ]
        if requires_gpu:
            docker_argv.extend(["--gpus", gpus_flag])
        docker_argv.extend([
            "-v", f"{repo_root}:/workspace",
            "-w", "/workspace",
            "-e", "HF_TOKEN",
            image,
            "python3", *prof_args,
        ])
        exec_argv = docker_argv
        display_shell = " ".join(shlex.quote(a) for a in docker_argv)

    elif exec_mode == "ssh":
        ssh_target = str(exec_cfg.get("ssh_target") or "").strip()
        ssh_port = int(exec_cfg.get("ssh_port") or 22)
        ssh_key = str(exec_cfg.get("ssh_key") or "").strip()
        has_ssh_password = bool(str(exec_cfg.get("ssh_password") or "").strip())
        remote_repo = str(exec_cfg.get("remote_repo") or "").strip()
        # remote_runtime: "docker" | "nerdctl" | "python" (also accept legacy bool remote_docker)
        remote_runtime = str(exec_cfg.get("remote_runtime") or "").strip().lower()
        if remote_runtime not in ("docker", "nerdctl", "python"):
            remote_runtime = "docker" if bool(exec_cfg.get("remote_docker", True)) else "python"
        gpu_spec = str(exec_cfg.get("gpu_devices") or "0").strip()
        image = str(exec_cfg.get("docker_image") or DEFAULT_VLLM_DOCKER_IMAGE).strip()
        remote_python = str(exec_cfg.get("remote_python") or "python3").strip()
        sudo_prefix = ["sudo", "-n", "--"] if exec_cfg.get("remote_sudo") is True else []

        if not ssh_target or not _SSH_TARGET_RE.match(ssh_target):
            errors.append("SSH 目标格式无效（示例：user@10.0.0.8 或 ~/.ssh/config 中的 Host 别名）")
        if not (1 <= ssh_port <= 65535):
            errors.append("SSH 端口必须在 1..65535 之间")
        if not remote_repo or not remote_repo.startswith("/"):
            errors.append("远程项目目录必须是绝对路径（例如 /home/user/LLMServingSim-ns3）")

        ssh_key_expanded = os.path.expanduser(ssh_key) if ssh_key else ""
        if ssh_key and not Path(ssh_key_expanded).is_file():
            errors.append(f"找不到指定的 SSH 私钥文件：{ssh_key}")

        if remote_runtime in ("docker", "nerdctl"):
            gpus_flag = f"device={gpu_spec}" if (gpu_spec and not gpu_spec.startswith("device=") and gpu_spec != "all") else (gpu_spec or "all")
            remote_cmd_parts = [
                *sudo_prefix,
                remote_runtime, "run", "--rm", "--ipc=host",
                *(["--gpus", gpus_flag] if requires_gpu else []),
                "-v", f"{remote_repo}:/workspace",
                "-w", "/workspace",
                image,
                "python3", *prof_args,
            ]
            remote_shell = " ".join(shlex.quote(x) for x in remote_cmd_parts)
        else:
            remote_cmd_parts = [*sudo_prefix, remote_python, *prof_args]
            env_prefix = ""
            if gpu_spec and requires_gpu:
                if sudo_prefix:
                    remote_cmd_parts = [*sudo_prefix, "env", f"CUDA_VISIBLE_DEVICES={gpu_spec}", remote_python, *prof_args]
                else:
                    env_prefix = f"CUDA_VISIBLE_DEVICES={shlex.quote(gpu_spec)} "
            remote_shell = (
                f"cd {shlex.quote(remote_repo)} && {env_prefix}"
                + " ".join(shlex.quote(x) for x in remote_cmd_parts)
            )

        ssh_base_opts: list[str] = [
            "-o", "ConnectTimeout=10",
            "-o", "StrictHostKeyChecking=accept-new",
            "-p", str(ssh_port),
        ]
        if not has_ssh_password:
            ssh_base_opts = ["-o", "BatchMode=yes", *ssh_base_opts]
        if ssh_key_expanded:
            ssh_base_opts.extend(["-i", ssh_key_expanded])

        exec_argv = ["ssh", *ssh_base_opts, ssh_target, remote_shell]
        display_shell = " ".join(shlex.quote(a) for a in exec_argv)

        if bool(exec_cfg.get("auto_rsync", True)) and hardware and remote_repo and ssh_target:
            local_dest = str((repo_root / "profiler" / "perf" / hardware).resolve()) + "/"
            remote_src = f"{ssh_target}:{remote_repo.rstrip('/')}/profiler/perf/{hardware}/"
            rsync_ssh_e = " ".join(shlex.quote(x) for x in ["ssh", *ssh_base_opts])
            rsync_argv = [
                "rsync", "-az", "--progress",
                "-e", rsync_ssh_e,
                remote_src,
                local_dest,
            ]
            display_rsync = " ".join(shlex.quote(a) for a in rsync_argv)

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "cmd": cmd,
        "requires_gpu": requires_gpu,
        "profiler_cmd": py_cmd_display,
        "exec_argv": exec_argv,
        "display_shell": display_shell,
        "rsync_argv": rsync_argv,
        "display_rsync": display_rsync,
    }


def probe_ssh_target(
    target: str,
    port: int = 22,
    remote_repo: str = "",
    ssh_key: str = "",
    ssh_password: str = "",
) -> dict[str, Any]:
    """Test SSH connectivity (key or temporary password) and probe GPUs / Docker / repo."""
    target = target.strip()
    if not target or not _SSH_TARGET_RE.match(target):
        return {"ok": False, "error": "SSH 目标格式无效（示例：user@10.0.0.8 或 ~/.ssh/config 别名）", "gpus": []}
    if not shutil.which("ssh"):
        return {"ok": False, "error": "本机未安装 ssh 客户端", "gpus": []}

    ssh_key_expanded = os.path.expanduser(ssh_key.strip()) if ssh_key.strip() else ""
    if ssh_key.strip() and not Path(ssh_key_expanded).is_file():
        return {"ok": False, "error": f"找不到指定的 SSH 私钥文件：{ssh_key}", "gpus": []}

    checks = [
        "echo '__GPU__'; nvidia-smi -L 2>&1 || true",
        "echo '__DOCKER__'; docker --version 2>&1 || true; nerdctl --version 2>&1 || true",
    ]
    if remote_repo.strip():
        checks.append(
            f"echo '__REPO__'; test -d {shlex.quote(remote_repo.strip())} && echo 'EXISTS' || echo 'MISSING'"
        )
    remote_cmd = "; ".join(checks)

    ssh_args = [
        "ssh",
        "-o", "ConnectTimeout=8",
        "-o", "StrictHostKeyChecking=accept-new",
        "-p", str(int(port)),
    ]
    if not ssh_password:
        ssh_args.extend(["-o", "BatchMode=yes"])
    if ssh_key_expanded:
        ssh_args.extend(["-i", ssh_key_expanded])
    ssh_args.extend([target, remote_cmd])

    try:
        with _ssh_password_env(ssh_password) as extra_env:
            env = os.environ.copy()
            env.update(extra_env)
            res = subprocess.run(
                ssh_args,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                env=env,
                start_new_session=True,
                timeout=15,
            )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "SSH 连接超时（15 秒）", "gpus": []}
    except Exception as exc:
        return {"ok": False, "error": f"SSH 调用失败：{exc}", "gpus": []}

    if res.returncode != 0:
        err = (res.stderr or res.stdout or "").strip() or f"SSH 返回码 {res.returncode}"
        return {"ok": False, "error": f"SSH 连接失败（请检查私钥、密码或免密配置）：{err}", "gpus": []}

    out = res.stdout
    gpus = [ln.strip() for ln in out.splitlines() if ln.strip().startswith("GPU ")]
    docker_ver = ""
    if "__DOCKER__" in out:
        part = out.split("__DOCKER__", 1)[1].split("__REPO__", 1)[0].strip()
        vers = [
            ln.strip() for ln in part.splitlines()
            if "Docker version" in ln or "nerdctl version" in ln
        ]
        docker_ver = " / ".join(vers)
    repo_exists = None
    if "__REPO__" in out:
        repo_exists = "EXISTS" in out.split("__REPO__", 1)[1]

    return {
        "ok": True,
        "gpus": gpus,
        "docker_version": docker_ver,
        "repo_exists": repo_exists,
        "error": None,
    }


def export_perf_bundle(repo_root: Path, hardware: str, model: str | None = None) -> tuple[bytes, str]:
    """Pack ``profiler/perf/<hardware>[/<model>]`` into an in-memory ``.tar.gz`` archive."""
    repo_root = Path(repo_root).resolve()
    perf_root = (repo_root / "profiler" / "perf").resolve()
    if not _HW_NAME_RE.match(hardware):
        raise ValueError("无效的硬件名称")

    if model:
        target = (perf_root / hardware / model).resolve()
        safe_model = model.replace("/", "_")
        fname = f"perf_{hardware}_{safe_model}.tar.gz"
    else:
        target = (perf_root / hardware).resolve()
        fname = f"perf_{hardware}.tar.gz"

    try:
        target.relative_to(perf_root)
    except ValueError as exc:
        raise ValueError("路径越界") from exc

    if not target.is_dir():
        raise FileNotFoundError(f"未找到性能目录：{target.relative_to(repo_root)}")

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for f in sorted(target.rglob("*")):
            if f.is_file():
                arcname = str(f.relative_to(perf_root))
                tf.add(str(f), arcname=arcname)
    return buf.getvalue(), fname


def _normalize_archive_relpath(raw_name: str) -> Path | None:
    """Validate and normalize an archive member path relative to ``profiler/perf/``."""
    cleaned = raw_name.replace("\\", "/").lstrip("./")
    if not cleaned or cleaned.endswith("/"):
        return None
    for prefix in ("profiler/perf/", "perf/"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):]
    p = Path(cleaned)
    if p.is_absolute() or ".." in p.parts or len(p.parts) < 2:
        raise ValueError(f"压缩包内存在非法路径：{raw_name}")
    if not _HW_NAME_RE.match(p.parts[0]):
        raise ValueError(f"压缩包顶层硬件目录名无效：{p.parts[0]}")
    return p


def import_perf_archive(repo_root: Path, filename: str, data: bytes) -> dict[str, Any]:
    """Safely extract an uploaded ``.tar.gz`` / ``.tgz`` / ``.zip`` into ``profiler/perf/``."""
    repo_root = Path(repo_root).resolve()
    perf_root = (repo_root / "profiler" / "perf").resolve()
    perf_root.mkdir(parents=True, exist_ok=True)

    lower = (filename or "").lower()
    extracted: list[str] = []
    top_dirs: set[str] = set()

    if lower.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tf:
            members = tf.getmembers()
            plan: list[tuple[tarfile.TarInfo, Path]] = []
            for m in members:
                if m.issym() or m.islnk() or m.isdev():
                    raise ValueError(f"压缩包不允许包含链接或设备文件：{m.name}")
                if not m.isfile():
                    continue
                rel = _normalize_archive_relpath(m.name)
                if rel is None:
                    continue
                dest = (perf_root / rel).resolve()
                dest.relative_to(perf_root)
                plan.append((m, dest))
            if not plan:
                raise ValueError("压缩包内未找到有效的性能库文件")
            for m, dest in plan:
                dest.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(m)
                if src is not None:
                    dest.write_bytes(src.read())
                    rel_s = str(dest.relative_to(perf_root))
                    extracted.append(rel_s)
                    top_dirs.add(rel_s.split("/", 1)[0])
    elif lower.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data), mode="r") as zf:
            plan_z: list[tuple[zipfile.ZipInfo, Path]] = []
            for info in zf.infolist():
                if info.is_dir():
                    continue
                rel = _normalize_archive_relpath(info.filename)
                if rel is None:
                    continue
                dest = (perf_root / rel).resolve()
                dest.relative_to(perf_root)
                plan_z.append((info, dest))
            if not plan_z:
                raise ValueError("ZIP 压缩包内未找到有效的性能库文件")
            for info, dest in plan_z:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(info))
                rel_s = str(dest.relative_to(perf_root))
                extracted.append(rel_s)
                top_dirs.add(rel_s.split("/", 1)[0])
    else:
        raise ValueError("仅支持上传 .tar.gz / .tgz / .zip 格式的性能包")

    return {
        "ok": True,
        "extracted_count": len(extracted),
        "top_dirs": sorted(top_dirs),
    }


def load_ssh_targets(runs_root: Path) -> list[dict[str, Any]]:
    saved: list[dict[str, Any]] = []
    path = Path(runs_root) / "profiler_ssh_targets.json"
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict):
                        item.setdefault("source", "saved")
                        item.setdefault("ssh_key", "")
                        saved.append(item)
        except Exception:
            pass
    seen = {str(x.get("ssh_target") or "") for x in saved}
    for cfg_entry in parse_local_ssh_config():
        if cfg_entry["ssh_target"] not in seen:
            saved.append(cfg_entry)
    return saved


def save_ssh_targets(runs_root: Path, targets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for t in targets[:20]:
        if not isinstance(t, dict) or t.get("source") == "ssh_config":
            continue
        host = str(t.get("ssh_target") or "").strip()
        if not host or not _SSH_TARGET_RE.match(host):
            continue
        cleaned.append({
            "label": str(t.get("label") or host).strip()[:64],
            "ssh_target": host,
            "ssh_port": max(1, min(65535, int(t.get("ssh_port") or 22))),
            "ssh_key": str(t.get("ssh_key") or "").strip()[:256],
            "remote_repo": str(t.get("remote_repo") or "").strip()[:256],
            "remote_runtime": str(t.get("remote_runtime") or ("docker" if t.get("remote_docker", True) else "python")).strip()[:16],
            "remote_sudo": t.get("remote_sudo") is True,
            "docker_image": str(t.get("docker_image") or DEFAULT_VLLM_DOCKER_IMAGE).strip()[:128],
            "gpu_devices": str(t.get("gpu_devices") or "0").strip()[:64],
            "source": "saved",
        })
    path = Path(runs_root) / "profiler_ssh_targets.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cleaned, indent=2, ensure_ascii=False), encoding="utf-8")
    return load_ssh_targets(runs_root)


@dataclass
class ProfilerJobRecord:
    job_id: str
    name: str
    cmd: str
    hardware: str
    model: str
    exec_mode: str
    status: str  # queued | running | syncing | succeeded | failed | cancelled
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    exit_code: int | None = None
    error: str | None = None
    display_shell: str = ""
    display_rsync: str = ""
    exec_argv: list[str] = field(default_factory=list)
    rsync_argv: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ProfilerJobManager:
    """Manages queued/running profiler jobs with persistent state and SSE log streaming."""

    def __init__(self, repo_root: Path, runs_root: Path, max_concurrent: int = 1) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.jobs_root = (Path(runs_root) / "profiler_jobs").resolve()
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self._max_concurrent = max(1, int(max_concurrent))

        self._lock = threading.Lock()
        self._records: dict[str, ProfilerJobRecord] = {}
        self._queue: list[str] = []
        self._procs: dict[str, subprocess.Popen[bytes]] = {}
        self._ephemeral_env: dict[str, dict[str, str]] = {}
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()

        self._load_existing()
        self._dispatcher = threading.Thread(target=self._dispatch_loop, daemon=True)
        self._dispatcher.start()

    def _load_existing(self) -> None:
        for child in sorted(self.jobs_root.iterdir()):
            if not child.is_dir():
                continue
            jfile = child / "job.json"
            if not jfile.is_file():
                continue
            try:
                data = json.loads(jfile.read_text(encoding="utf-8"))
                rec = ProfilerJobRecord(**{
                    k: v for k, v in data.items() if k in ProfilerJobRecord.__dataclass_fields__
                })
                if rec.status in ("queued", "running", "syncing"):
                    rec.status = "cancelled"
                    rec.error = "WebUI 服务重启，任务已中断"
                    rec.finished_at = _now_iso()
                    self._persist(rec)
                self._records[rec.job_id] = rec
            except Exception:
                continue

    def _persist(self, rec: ProfilerJobRecord) -> None:
        jdir = self.jobs_root / rec.job_id
        jdir.mkdir(parents=True, exist_ok=True)
        tmp = jdir / "job.json.tmp"
        tmp.write_text(json.dumps(rec.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(jdir / "job.json")

    def job_dir(self, job_id: str) -> Path:
        if not _JOB_ID_RE.match(job_id):
            raise ValueError(f"Invalid job_id: {job_id!r}")
        p = (self.jobs_root / job_id).resolve()
        p.relative_to(self.jobs_root)
        return p

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            recs = sorted(self._records.values(), key=lambda r: r.created_at, reverse=True)
            return [r.to_dict() for r in recs]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._records.get(job_id)
            return rec.to_dict() if rec else None

    def submit(self, spec: dict[str, Any]) -> ProfilerJobRecord:
        built = build_profiler_command(spec, self.repo_root)
        if not built["ok"]:
            raise ValueError("；".join(built["errors"]))

        job_id = f"prof_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        jdir = self.jobs_root / job_id
        jdir.mkdir(parents=True, exist_ok=True)

        sanitized = _sanitize_spec_for_disk(spec)
        (jdir / "spec.json").write_text(json.dumps(sanitized, indent=2, ensure_ascii=False), encoding="utf-8")

        exec_cfg = spec.get("exec") or {}
        exec_mode = str(exec_cfg.get("mode") or "local").strip()
        cmd = built["cmd"]
        hardware = str(spec.get("hardware") or "").strip()
        model = str(spec.get("model") or "").strip()
        default_name = f"{cmd} · {hardware}" + (f" · {model.split('/')[-1]}" if model else "")

        rec = ProfilerJobRecord(
            job_id=job_id,
            name=str(spec.get("name") or default_name).strip(),
            cmd=cmd,
            hardware=hardware,
            model=model,
            exec_mode=exec_mode,
            status="queued",
            created_at=_now_iso(),
            display_shell=built["display_shell"],
            display_rsync=built["display_rsync"],
            exec_argv=built["exec_argv"],
            rsync_argv=built["rsync_argv"],
        )

        # Keep ephemeral env (CUDA_VISIBLE_DEVICES / HF_TOKEN / SSH password) in memory only
        env_extra: dict[str, str] = {}
        gpu_dev = str(exec_cfg.get("gpu_devices") or "").strip()
        if exec_mode == "local" and gpu_dev and built["requires_gpu"]:
            env_extra["CUDA_VISIBLE_DEVICES"] = gpu_dev
        hf_token = str(exec_cfg.get("hf_token") or "").strip()
        if hf_token:
            env_extra["HF_TOKEN"] = hf_token
        ssh_pw = str(exec_cfg.get("ssh_password") or "").strip()
        if exec_mode == "ssh" and ssh_pw:
            env_extra["__SSH_PASSWORD__"] = ssh_pw

        with self._lock:
            self._records[job_id] = rec
            self._ephemeral_env[job_id] = env_extra
            self._persist(rec)
            self._queue.append(job_id)
        self._wake_event.set()
        return rec

    def _running_count_locked(self) -> int:
        return sum(1 for r in self._records.values() if r.status in ("running", "syncing"))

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
                        self._persist(rec)
                if next_id is None:
                    break
                t = threading.Thread(target=self._execute_job, args=(next_id,), daemon=True)
                t.start()

    def _run_subprocess(
        self,
        job_id: str,
        argv: list[str],
        log_path: Path,
        env_extra: dict[str, str],
    ) -> int:
        env = os.environ.copy()
        env.update(env_extra)
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(
            argv,
            cwd=str(self.repo_root),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        with self._lock:
            self._procs[job_id] = proc
        try:
            with log_path.open("ab") as fh:
                assert proc.stdout is not None
                for chunk in iter(lambda: proc.stdout.read(4096), b""):
                    fh.write(chunk)
                    fh.flush()
            return proc.wait()
        finally:
            with self._lock:
                self._procs.pop(job_id, None)

    def _execute_job(self, job_id: str) -> None:
        jdir = self.job_dir(job_id)
        log_path = jdir / "stdout.log"
        log_path.touch()
        with self._lock:
            rec = self._records[job_id]
            argv = list(rec.exec_argv)
            rsync_argv = list(rec.rsync_argv) if rec.rsync_argv else None
            env_extra = self._ephemeral_env.pop(job_id, {})

        try:
            ssh_pw = env_extra.pop("__SSH_PASSWORD__", "")
            with _ssh_password_env(ssh_pw) as askpass_env:
                run_env = {**env_extra, **askpass_env}
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(f"[profiler] 启动命令：{rec.display_shell}\n\n")
                rc = self._run_subprocess(job_id, argv, log_path, run_env)

                # Optional rsync back after successful remote SSH profiling
                if rc == 0 and rsync_argv:
                    with self._lock:
                        if rec.status == "cancelled":
                            return
                        rec.status = "syncing"
                        self._persist(rec)
                    (self.repo_root / "profiler" / "perf" / rec.hardware).mkdir(parents=True, exist_ok=True)
                    with log_path.open("a", encoding="utf-8") as fh:
                        fh.write(f"\n[profiler] 采集完成，开始通过 rsync 同步至本机：{rec.display_rsync}\n")
                    rc = self._run_subprocess(job_id, rsync_argv, log_path, askpass_env)

            with self._lock:
                rec.exit_code = rc
                rec.finished_at = _now_iso()
                if rec.status == "cancelled":
                    pass
                elif rc == 0:
                    rec.status = "succeeded"
                else:
                    rec.status = "failed"
                    rec.error = f"进程退出码 {rc}（请查看日志详情）"
                self._persist(rec)
        except Exception as exc:
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"\n[profiler] 执行异常：{exc}\n")
            with self._lock:
                rec.status = "failed"
                rec.error = str(exc)
                rec.finished_at = _now_iso()
                self._persist(rec)
        finally:
            self._wake_event.set()

    def _kill_proc_group(self, proc: subprocess.Popen[bytes]) -> None:
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(pgid, signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def cancel(self, job_id: str) -> ProfilerJobRecord | None:
        proc: subprocess.Popen[bytes] | None = None
        with self._lock:
            rec = self._records.get(job_id)
            if rec is None:
                return None
            if rec.status == "queued":
                if job_id in self._queue:
                    self._queue.remove(job_id)
                rec.status = "cancelled"
                rec.finished_at = _now_iso()
                self._persist(rec)
            elif rec.status in ("running", "syncing"):
                rec.status = "cancelled"
                rec.finished_at = _now_iso()
                self._persist(rec)
                proc = self._procs.get(job_id)
        if proc is not None:
            self._kill_proc_group(proc)
        self._wake_event.set()
        return rec

    def delete(self, job_id: str) -> bool:
        self.cancel(job_id)
        with self._lock:
            rec = self._records.pop(job_id, None)
        if rec is None:
            return False
        jdir = self.jobs_root / job_id
        if jdir.exists():
            shutil.rmtree(jdir, ignore_errors=True)
        return True

    def stream_log(self, job_id: str, start_offset: int = 0) -> Iterator[tuple[int, str]]:
        jdir = self.job_dir(job_id)
        log_path = jdir / "stdout.log"
        offset = max(0, int(start_offset))
        while True:
            if log_path.is_file():
                with log_path.open("rb") as fh:
                    fh.seek(offset)
                    chunk = fh.read(65536)
                    if chunk:
                        offset += len(chunk)
                        yield offset, chunk.decode("utf-8", errors="replace")
                        continue
            with self._lock:
                rec = self._records.get(job_id)
                done = rec is None or rec.status in ("succeeded", "failed", "cancelled")
            if done:
                if log_path.is_file():
                    with log_path.open("rb") as fh:
                        fh.seek(offset)
                        tail = fh.read()
                        if tail:
                            offset += len(tail)
                            yield offset, tail.decode("utf-8", errors="replace")
                break
            time.sleep(0.35)

    def shutdown(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        with self._lock:
            procs = list(self._procs.values())
        for p in procs:
            self._kill_proc_group(p)
