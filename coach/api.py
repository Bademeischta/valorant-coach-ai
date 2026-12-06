"""REST-API + Auslieferung der Web-Oberfläche."""

from __future__ import annotations

import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from coach import __version__, knowledge
from coach.config import ALLOWED_VIDEO_EXTENSIONS, Settings, get_settings
from coach.jobs import JobRunner, JobStore
from coach.pipeline import Analyzer
from coach.pro_library import ProLibrary
from coach.report_md import to_markdown

WEB_DIR = Path(__file__).parent / "web"
FRAME_NAME = re.compile(r"^m\d{2}_f\d{1,2}\.jpg$")
VIDEO_TYPES = {".mp4": "video/mp4", ".m4v": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime",
               ".mkv": "video/x-matroska", ".avi": "video/x-msvideo"}
CHUNK = 1024 * 1024


def create_app(settings: Settings | None = None, analyzer_factory=None) -> FastAPI:
    settings = settings or get_settings()
    store = JobStore(settings.jobs_dir)
    library = ProLibrary(settings.pro_dir)
    factory = analyzer_factory or (lambda: Analyzer(settings, library=library))
    runner = JobRunner(store, factory)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        store.recover()
        yield
        runner.pool.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="Valorant Coach AI", version=__version__, lifespan=lifespan)
    app.state.store = store
    app.state.library = library
    app.state.runner = runner
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    # ---------------------------------------------------------------- Helfer
    async def save_upload(file: UploadFile, target_dir: Path) -> Path:
        ext = Path(file.filename or "").suffix.lower()
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            raise HTTPException(400, f"Dateityp {ext or '?'} wird nicht unterstützt. Erlaubt: "
                                     + ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS)))
        target = target_dir / f"input{ext}"
        limit = settings.max_upload_mb * 1024 * 1024
        size = 0
        with open(target, "wb") as out:
            while chunk := await file.read(CHUNK):
                size += len(chunk)
                if size > limit:
                    out.close()
                    target.unlink(missing_ok=True)
                    raise HTTPException(413, f"Datei ist größer als {settings.max_upload_mb} MB.")
                out.write(chunk)
        if size == 0:
            target.unlink(missing_ok=True)
            raise HTTPException(400, "Leere Datei hochgeladen.")
        return target

    def get_job(job_id: str, kind: str) -> dict:
        job = store.get(job_id)
        if job is None or job.get("kind") != kind:
            raise HTTPException(404, "Analyse nicht gefunden.")
        return job

    def require_model() -> None:
        if settings.llm_backend == "local" and not settings.local_model_path.is_file():
            raise HTTPException(503, "Das lokale Modell fehlt. Trainiere es zuerst mit `python -m coach train manifest.json`.")

    # ------------------------------------------------------------------- UI
    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/config")
    def config() -> dict:
        return {
            "version": __version__,
            "backend": settings.llm_backend,
            "has_model": settings.llm_backend == "local" and settings.local_model_path.is_file(),
            "max_moments": settings.max_moments,
            "max_upload_mb": settings.max_upload_mb,
            "maps": sorted(knowledge.maps().keys()),
            "agents": knowledge.all_agents(),
            "ranks": knowledge.RANKS,
            "extensions": sorted(ALLOWED_VIDEO_EXTENSIONS),
        }

    # ------------------------------------------------------------ Analysen
    @app.post("/api/analyses", status_code=201)
    async def create_analysis(
        file: UploadFile = File(...),
        map: str = Form(""),
        agent: str = Form(""),
        rank: str = Form(""),
        tone: str = Form("direkt"),
        notes: str = Form(""),
    ) -> dict:
        require_model()
        hints = {"map": map.strip()[:40], "agent": agent.strip()[:40], "rank": rank.strip()[:40],
                 "notes": notes.strip()[:500]}
        job = store.create(
            "analysis", Path(file.filename or "video").name[:200],
            hints={k: v for k, v in hints.items() if v},
            tone=tone if tone in ("direkt", "konstruktiv") else "direkt",
        )
        try:
            await save_upload(file, store.dir(job["id"]))
        except HTTPException:
            store.delete(job["id"])
            raise
        runner.submit(job["id"])
        return store.get(job["id"])

    @app.get("/api/analyses")
    def list_analyses() -> list[dict]:
        return store.list("analysis")

    @app.get("/api/analyses/{job_id}")
    def get_analysis(job_id: str) -> dict:
        job = get_job(job_id, "analysis")
        return {"job": job, "result": store.result(job_id) if job["status"] == "done" else None}

    @app.post("/api/analyses/{job_id}/retry")
    def retry_analysis(job_id: str) -> dict:
        job = get_job(job_id, "analysis")
        if job["status"] in ("queued", "processing"):
            raise HTTPException(409, "Analyse läuft bereits.")
        if store.video_path(job_id) is None:
            raise HTTPException(410, "Das Video ist nicht mehr vorhanden.")
        require_model()
        runner.submit(job_id)
        return store.get(job_id)

    @app.delete("/api/analyses/{job_id}", status_code=204)
    def delete_analysis(job_id: str) -> None:
        job = get_job(job_id, "analysis")
        if job["status"] == "processing":
            raise HTTPException(409, "Eine laufende Analyse kann nicht gelöscht werden.")
        store.delete(job_id)

    @app.get("/api/analyses/{job_id}/frames/{name}")
    def get_frame(job_id: str, name: str) -> FileResponse:
        get_job(job_id, "analysis")
        if not FRAME_NAME.match(name):
            raise HTTPException(400, "Ungültiger Frame-Name.")
        path = store.dir(job_id) / "frames" / name
        if not path.is_file():
            raise HTTPException(404, "Frame nicht gefunden.")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/analyses/{job_id}/video")
    def get_video(job_id: str) -> FileResponse:
        get_job(job_id, "analysis")
        path = store.video_path(job_id)
        if path is None:
            raise HTTPException(404, "Video nicht gefunden.")
        return FileResponse(path, media_type=VIDEO_TYPES.get(path.suffix.lower(), "application/octet-stream"))

    @app.get("/api/analyses/{job_id}/report.md")
    def get_markdown(job_id: str) -> PlainTextResponse:
        get_job(job_id, "analysis")
        result = store.result(job_id)
        if result is None:
            raise HTTPException(404, "Noch kein Report vorhanden.")
        return PlainTextResponse(
            to_markdown(result),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="valorant-coach-{job_id}.md"'},
        )

    # -------------------------------------------------------- Pro-Bibliothek
    @app.get("/api/pro/refs")
    def list_refs() -> list[dict]:
        return library.list()

    @app.delete("/api/pro/refs/{ref_id}", status_code=204)
    def delete_ref(ref_id: str) -> None:
        if not library.delete(ref_id):
            raise HTTPException(404, "Referenz nicht gefunden.")

    @app.get("/api/pro/refs/{ref_id}/frame")
    def ref_frame(ref_id: str) -> FileResponse:
        path = library.frame_path(ref_id)
        if path is None:
            raise HTTPException(404, "Bild nicht gefunden.")
        return FileResponse(path, media_type="image/jpeg")

    @app.post("/api/pro/ingest", status_code=201)
    async def ingest_pro(
        file: UploadFile = File(...),
        player: str = Form(""),
        team: str = Form(""),
        map: str = Form(""),
        agent: str = Form(""),
        event: str = Form(""),
        max_moments: int = Form(12),
    ) -> dict:
        if settings.llm_backend == "local":
            raise HTTPException(400, "Für das lokale Training brauchst du annotierte Pro-Szenen in einem Manifest.")
        meta = {"player": player.strip()[:60], "team": team.strip()[:60], "map": map.strip()[:40],
                "agent": agent.strip()[:40], "event": event.strip()[:80]}
        job = store.create(
            "pro_ingest", Path(file.filename or "pro-vod").name[:200],
            meta={k: v for k, v in meta.items() if v}, max_moments=max(1, min(int(max_moments), 40)),
        )
        try:
            await save_upload(file, store.dir(job["id"]))
        except HTTPException:
            store.delete(job["id"])
            raise
        runner.submit(job["id"])
        return store.get(job["id"])

    @app.get("/api/pro/jobs")
    def list_pro_jobs() -> list[dict]:
        return store.list("pro_ingest")

    @app.get("/api/pro/jobs/{job_id}")
    def get_pro_job(job_id: str) -> dict:
        return get_job(job_id, "pro_ingest")

    return app

