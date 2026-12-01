"""FastAPI backend for LLMServingSim WebUI.

Serves the single-page HTML studio and provides REST + SSE endpoints for:
- CLI flag metadata (introspected from ``serving.cli_args``)
- Repository catalogs (models, hardware, cluster templates, workloads)
- Authoritative configuration validation
- Command preview & ``run.sh`` export
- Saving config snapshots into ``webui_runs/saved/`` (never mutating repo templates)
- Run submission, concurrency control (default max 8, runtime configurable),
  SSE log streaming, cancellation, artifact browsing, and ns-3 plot generation.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import re
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .comm_timeline import build_comm_timeline
from .command import format_command_preview
from .defaults import build_default_16gpu_2node_spec
from .meta import (
    export_cli_metadata,
    list_clusters,
    list_hardware,
    list_models,
    list_workloads,
)
from .results import (
    disk_usage_bytes,
    generate_ns3_plots,
    list_run_files,
    resolve_safe_run_file,
    stream_ns3_dashboard,
)
from .runner import RunManager
from .validate import validate_spec

MAX_BODY_BYTES = 5 * 1024 * 1024  # 5 MiB upload limit
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,120}$")


def create_app(
    repo_root: Path | None = None,
    runs_root: Path | None = None,
    max_concurrent: int = 8,
) -> FastAPI:
    root = (repo_root or Path.cwd()).resolve()
    rroot = (runs_root or (root / "webui_runs")).resolve()
    static_dir = Path(__file__).resolve().parent / "static"
    saved_dir = rroot / "saved"
    saved_dir.mkdir(parents=True, exist_ok=True)

    manager = RunManager(repo_root=root, runs_root=rroot, max_concurrent=max_concurrent)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            manager.shutdown()

    app = FastAPI(title="LLMServingSim WebUI", version="0.1.0", lifespan=_lifespan)
    app.state.repo_root = root
    app.state.runs_root = rroot
    app.state.manager = manager

    async def _read_json_body(request: Request) -> dict[str, Any]:
        raw = await request.body()
        if len(raw) > MAX_BODY_BYTES:
            raise HTTPException(status_code=413, detail="Request payload exceeds 5 MiB limit")
        try:
            data = json.loads(raw.decode("utf-8")) if raw else {}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")
        return data

    # --- Static SPA ---
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> FileResponse:
        index_html = static_dir / "index.html"
        if not index_html.is_file():
            raise HTTPException(status_code=404, detail="index.html not found")
        return FileResponse(str(index_html), media_type="text/html; charset=utf-8")

    # --- Metadata & Catalogs ---
    @app.get("/api/defaults")
    def api_defaults() -> dict[str, Any]:
        return build_default_16gpu_2node_spec()

    @app.get("/api/meta/cli")
    def api_meta_cli() -> dict[str, Any]:
        return export_cli_metadata()

    @app.get("/api/catalog/models")
    def api_catalog_models() -> list[dict[str, Any]]:
        return list_models(root)

    @app.get("/api/catalog/hardware")
    def api_catalog_hardware() -> list[dict[str, Any]]:
        return list_hardware(root)

    @app.get("/api/catalog/clusters")
    def api_catalog_clusters() -> list[dict[str, Any]]:
        return list_clusters(root)

    @app.get("/api/catalog/clusters/{name}")
    def api_get_cluster(name: str) -> dict[str, Any]:
        if not _SAFE_NAME_RE.match(name) or not name.endswith(".json"):
            raise HTTPException(status_code=400, detail="Invalid cluster filename")
        target = (root / "configs" / "cluster" / name).resolve()
        try:
            target.relative_to((root / "configs" / "cluster").resolve())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid path") from exc
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"Cluster template not found: {name}")
        return json.loads(target.read_text(encoding="utf-8"))

    @app.get("/api/catalog/workloads")
    def api_catalog_workloads() -> list[dict[str, Any]]:
        return list_workloads(root)

    # --- Saved configs inside webui_runs/saved/ (never writes to repo configs/) ---
    @app.get("/api/saved")
    def api_list_saved() -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for path in sorted(saved_dir.glob("*.json"), reverse=True):
            st = path.stat()
            items.append({
                "name": path.name,
                "path": f"webui_runs/saved/{path.name}",
                "size_bytes": st.st_size,
                "mtime": st.st_mtime,
            })
        return items

    @app.post("/api/saved")
    async def api_save_config(request: Request) -> dict[str, Any]:
        body = await _read_json_body(request)
        name = str(body.get("name") or f"config_{int(time.time())}.json").strip()
        if not name.endswith(".json"):
            name += ".json"
        if not _SAFE_NAME_RE.match(name):
            raise HTTPException(status_code=400, detail="Invalid filename (use letters, digits, ., _, -)")
        payload = body.get("content")
        if payload is None:
            raise HTTPException(status_code=400, detail="Missing 'content' field")
        target = (saved_dir / name).resolve()
        try:
            target.relative_to(saved_dir.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid path") from exc
        overwrite = bool(body.get("overwrite", False))
        if target.exists() and not overwrite:
            raise HTTPException(status_code=409, detail=f"File already exists: {name}")
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return {
            "ok": True,
            "name": name,
            "path": f"webui_runs/saved/{name}",
        }

    @app.get("/api/saved/{name}")
    def api_get_saved(name: str) -> Any:
        if not _SAFE_NAME_RE.match(name):
            raise HTTPException(status_code=400, detail="Invalid filename")
        target = (saved_dir / name).resolve()
        try:
            target.relative_to(saved_dir.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid path") from exc
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Saved file not found")
        return json.loads(target.read_text(encoding="utf-8"))

    # --- Settings (max_concurrent, disk usage) ---
    @app.get("/api/settings")
    def api_get_settings() -> dict[str, Any]:
        return {
            "max_concurrent": manager.max_concurrent,
            "runs_disk_bytes": disk_usage_bytes(rroot),
            "runs_root": str(rroot),
        }

    @app.put("/api/settings")
    async def api_put_settings(request: Request) -> dict[str, Any]:
        body = await _read_json_body(request)
        if "max_concurrent" in body:
            try:
                val = int(body["max_concurrent"])
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=400, detail="max_concurrent must be an integer") from exc
            manager.set_max_concurrent(val)
        return {
            "max_concurrent": manager.max_concurrent,
            "runs_disk_bytes": disk_usage_bytes(rroot),
        }

    # --- Validation & Command Preview ---
    @app.post("/api/validate")
    async def api_validate(request: Request) -> dict[str, Any]:
        spec = await _read_json_body(request)
        return validate_spec(spec, root)

    @app.post("/api/command")
    async def api_command(request: Request) -> dict[str, Any]:
        spec = await _read_json_body(request)
        return format_command_preview(spec)

    # --- Runs ---
    @app.get("/api/runs")
    def api_list_runs() -> list[dict[str, Any]]:
        return manager.list_runs()

    @app.post("/api/runs")
    async def api_create_run(request: Request) -> dict[str, Any]:
        spec = await _read_json_body(request)
        check = validate_spec(spec, root)
        if not check["ok"]:
            return JSONResponse(status_code=422, content={"detail": "Validation failed", **check})
        rec = manager.submit(spec)
        return {"run_id": rec.run_id, "status": rec.status, "record": rec.to_dict()}

    @app.get("/api/runs/{run_id}")
    def api_get_run(run_id: str) -> dict[str, Any]:
        try:
            data = manager.get_run(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if data is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return data

    @app.post("/api/runs/{run_id}/cancel")
    def api_cancel_run(run_id: str) -> dict[str, Any]:
        rec = manager.cancel(run_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return rec.to_dict()

    @app.post("/api/runs/{run_id}/retry")
    def api_retry_run(run_id: str) -> dict[str, Any]:
        try:
            rdir = manager.run_dir(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        spec_file = rdir / "spec.json"
        if not spec_file.is_file():
            raise HTTPException(status_code=404, detail="Original spec.json not found for retry")
        spec = json.loads(spec_file.read_text(encoding="utf-8"))
        rec = manager.submit(spec)
        return {"run_id": rec.run_id, "status": rec.status, "record": rec.to_dict()}

    @app.delete("/api/runs/{run_id}")
    def api_delete_run(run_id: str) -> dict[str, Any]:
        ok = manager.delete(run_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Run not found")
        return {"ok": True, "run_id": run_id}

    @app.get("/api/runs/{run_id}/log")
    def api_stream_log(
        run_id: str,
        request: Request,
        stream: str = Query(default="stdout"),
    ) -> StreamingResponse:
        if stream not in ("stdout", "stderr"):
            raise HTTPException(status_code=400, detail="stream must be 'stdout' or 'stderr'")
        try:
            rdir = manager.run_dir(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not rdir.is_dir():
            raise HTTPException(status_code=404, detail="Run not found")

        last_id = request.headers.get("last-event-id") or request.query_params.get("offset") or "0"
        try:
            start_offset = int(last_id)
        except ValueError:
            start_offset = 0

        def _event_gen():
            for next_offset, text in manager.stream_log(run_id, stream=stream, start_offset=start_offset):
                payload = json.dumps({"offset": next_offset, "text": text})
                yield f"id: {next_offset}\ndata: {payload}\n\n"
            yield "event: done\ndata: {}\n\n"

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/runs/{run_id}/comm-timeline")
    def api_run_comm_timeline(
        run_id: str,
        bins: int = Query(default=240, ge=20, le=600),
        start_ns: int | None = Query(default=None),
        end_ns: int | None = Query(default=None),
    ) -> dict[str, Any]:
        try:
            rdir = manager.run_dir(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not rdir.is_dir():
            raise HTTPException(status_code=404, detail="Run not found")
        ns3_dir = root / "astra-sim" / "inputs" / "runs" / run_id / "ns3"
        return build_comm_timeline(rdir, ns3_dir, bins=bins, start_ns=start_ns, end_ns=end_ns)

    @app.get("/api/runs/{run_id}/files")
    def api_list_run_files(run_id: str) -> list[dict[str, Any]]:
        try:
            rdir = manager.run_dir(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not rdir.is_dir():
            raise HTTPException(status_code=404, detail="Run not found")
        ns3_dir = root / "astra-sim" / "inputs" / "runs" / run_id / "ns3"
        return list_run_files(rdir, ns3_dir=ns3_dir)

    @app.get("/api/runs/{run_id}/files/{rel_path:path}")
    def api_download_run_file(run_id: str, rel_path: str) -> FileResponse:
        try:
            rdir = manager.run_dir(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        ns3_dir = root / "astra-sim" / "inputs" / "runs" / run_id / "ns3"
        target = resolve_safe_run_file(rdir, rel_path, ns3_dir=ns3_dir)
        if target is None:
            raise HTTPException(status_code=404, detail="File not found")
        if target.suffix.lower() == ".html":
            return FileResponse(str(target), media_type="text/html; charset=utf-8")
        return FileResponse(str(target), filename=target.name)

    @app.post("/api/runs/{run_id}/plots")
    def api_run_plots(run_id: str, force: bool = Query(default=False)) -> dict[str, Any]:
        try:
            rdir = manager.run_dir(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not rdir.is_dir():
            raise HTTPException(status_code=404, detail="Run not found")
        return manager.run_html_report(run_id, force=force)

    @app.get("/api/runs/{run_id}/plots/stream")
    def api_stream_plots(run_id: str, force: bool = Query(default=False)) -> StreamingResponse:
        try:
            rdir = manager.run_dir(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not rdir.is_dir():
            raise HTTPException(status_code=404, detail="Run not found")

        def _gen():
            for ev in manager.stream_html_report(run_id, force=force):
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app
