"""Entry point for ``python3 -m webui``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python3 -m webui",
        description="LLMServingSim local configuration studio and run manager",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="bind host (default: 127.0.0.1; use 0.0.0.0 inside Docker with -p 127.0.0.1:8765:8765)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="bind port (default: 8765)",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=8,
        help="maximum number of concurrent simulation runs (default: 8)",
    )
    parser.add_argument(
        "--runs-root",
        type=str,
        default="webui_runs",
        help="directory for run artifacts and saved configs (default: webui_runs)",
    )
    args = parser.parse_args()

    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(
            f"[WARNING] Binding WebUI to {args.host}:{args.port}. "
            "WebUI executes local simulation commands -- ensure the port is only "
            "forwarded to 127.0.0.1 on the host (e.g. -p 127.0.0.1:8765:8765).",
            file=sys.stderr,
        )

    try:
        import uvicorn
    except ModuleNotFoundError as exc:
        print(
            "Error: fastapi and uvicorn are required to run WebUI. "
            "Run inside the simulator container (scripts/docker-sim.sh) or install: "
            "pip3 install fastapi uvicorn",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    from .server import create_app

    repo_root = Path.cwd().resolve()
    runs_root = Path(args.runs_root)
    if not runs_root.is_absolute():
        runs_root = (repo_root / runs_root).resolve()

    app = create_app(
        repo_root=repo_root,
        runs_root=runs_root,
        max_concurrent=args.max_concurrent,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
