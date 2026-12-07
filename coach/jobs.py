"""Einfacher Job-Speicher im Dateisystem + Hintergrund-Worker."""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from coach.calibration import CalibrationError, calibrate, save_calibration, validate
from coach.pipeline import AnalysisError, Analyzer
from coach.video.probe import VideoError

log = logging.getLogger(__name__)

JOB_ID = re.compile(r"^[a-f0-9]{12}$")
ACTIVE = ("queued", "processing")


class JobStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ Basis
    def dir(self, job_id: str) -> Path:
        if not JOB_ID.match(job_id):
            raise KeyError(job_id)
        return self.root / job_id

    def create(self, kind: str, filename: str, **fields) -> dict:
        job_id = uuid.uuid4().hex[:12]
        self.dir(job_id).mkdir(parents=True)
        now = time.time()
        job = {
            "id": job_id,
            "kind": kind,
            "status": "queued",
            "progress": 0.0,
            "stage": "In Warteschlange",
            "filename": filename,
            "created_at": now,
            "updated_at": now,
            "error": None,
            "summary": None,
            **fields,
        }
        self._write(job)
        return job

    def _write(self, job: dict) -> None:
        path = self.dir(job["id"]) / "job.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    def get(self, job_id: str) -> dict | None:
        try:
            path = self.dir(job_id) / "job.json"
        except KeyError:
            return None
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None

    def update(self, job_id: str, **fields) -> dict | None:
        with self._lock:
            job = self.get(job_id)
            if job is None:
                return None
            job.update(fields)
            job["updated_at"] = time.time()
            self._write(job)
            return job

    def list(self, kind: str | None = None) -> list[dict]:
        jobs = []
        for path in self.root.glob("*/job.json"):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if kind is None or job.get("kind") == kind:
                jobs.append(job)
        return sorted(jobs, key=lambda j: j.get("created_at", 0), reverse=True)

    def delete(self, job_id: str) -> bool:
        try:
            d = self.dir(job_id)
        except KeyError:
            return False
        if not d.is_dir():
            return False
        shutil.rmtree(d)
        return True

    def result(self, job_id: str) -> dict | None:
        try:
            path = self.dir(job_id) / "result.json"
        except KeyError:
            return None
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def video_path(self, job_id: str) -> Path | None:
        try:
            d = self.dir(job_id)
        except KeyError:
            return None
        return next(iter(sorted(d.glob("input.*"))), None)

    # --------------------------------------------------------------- Komfort
    def recover(self) -> None:
        """Jobs, die beim letzten Beenden noch liefen, als abgebrochen markieren."""
        for job in self.list():
            if job.get("status") in ACTIVE:
                self.update(
                    job["id"], status="error", stage="Abgebrochen",
                    error="Der Server wurde während der Analyse beendet. Bitte erneut starten.",
                )

    def history(self, exclude: str | None = None, limit: int = 3) -> list[dict]:
        """Kompakte Zusammenfassung früherer Analysen für den Fortschrittsvergleich."""
        out = []
        for job in self.list("analysis"):
            if job["id"] == exclude or job.get("status") != "done":
                continue
            res = self.result(job["id"])
            if not res:
                continue
            rep = res.get("report", {})
            out.append(
                {
                    "datum": time.strftime("%Y-%m-%d", time.localtime(job["created_at"])),
                    "karte": (res.get("overview") or {}).get("map") or res.get("hints", {}).get("map"),
                    "agent": (res.get("overview") or {}).get("agent") or res.get("hints", {}).get("agent"),
                    "gesamtwert": rep.get("overall_score"),
                    "kategorien": {c["category"]: c["score"] for c in rep.get("category_scores", [])},
                    "schwächen": [w["title"] for w in rep.get("weaknesses", [])],
                }
            )
            if len(out) >= limit:
                break
        return out


    def shot_history(self, exclude: str | None = None, limit: int = 20) -> list[dict]:
        """Verlauf "Schüsse in Bewegung" über abgeschlossene Analysen, älteste zuerst."""
        out = []
        for job in self.list("analysis"):  # neueste zuerst
            summary = job.get("summary") or {}
            if job["id"] == exclude or job.get("status") != "done" or summary.get("moving_ratio") is None:
                continue
            out.append({
                "id": job["id"],
                "created_at": job["created_at"],
                "date": time.strftime("%d.%m.%Y", time.localtime(job["created_at"])),
                "filename": job.get("filename"),
                "map": summary.get("map"),
                "agent": summary.get("agent"),
                "moving_ratio": summary["moving_ratio"],
                "measured": summary.get("measured", 0),
                "calibrated": bool(summary.get("calibrated")),
                "validated": bool(summary.get("validated")),
            })
            if len(out) >= limit:
                break
        return out[::-1]


class JobRunner:
    """Arbeitet Jobs nacheinander im Hintergrund ab (eine Analyse gleichzeitig)."""

    def __init__(self, store: JobStore, analyzer_factory):
        self.store = store
        self.analyzer_factory = analyzer_factory
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="coach-job")

    def submit(self, job_id: str) -> None:
        self.store.update(job_id, status="queued", stage="In Warteschlange", progress=0.0, error=None)
        self.pool.submit(self._run, job_id)

    def _progress(self, job_id: str):
        last = {"t": 0.0}

        def cb(frac: float, stage: str) -> None:
            now = time.time()
            if now - last["t"] < 0.5 and frac < 1.0:
                return
            last["t"] = now
            self.store.update(job_id, progress=round(frac, 3), stage=stage)

        return cb

    def _run(self, job_id: str) -> None:
        job = self.store.get(job_id)
        if job is None:
            return
        video = self.store.video_path(job_id)
        self.store.update(job_id, status="processing", stage="Starte …", started_at=time.time())
        try:
            analyzer: Analyzer = self.analyzer_factory()
            if job["kind"] in ("calibration", "validation"):
                summary = self._calibrate(job_id, job, analyzer)
                self.store.update(job_id, status="done", progress=1.0, stage="Fertig", summary=summary,
                                  finished_at=time.time())
                return
            if video is None:
                raise AnalysisError("Videodatei fehlt.")
            if job["kind"] == "analysis":
                result = analyzer.analyze(
                    video,
                    self.store.dir(job_id),
                    hints=job.get("hints", {}),
                    tone=job.get("tone"),
                    history=self.store.history(exclude=job_id),
                    progress=self._progress(job_id),
                    shot_history=self.store.shot_history(exclude=job_id),
                )
                rep = result["report"]
                shots = (result.get("metrics") or {}).get("shots") or {}
                summary = {
                    "headline": rep.get("headline"),
                    "overall_score": rep.get("overall_score"),
                    "estimated_level": rep.get("estimated_level"),
                    "map": (result.get("overview") or {}).get("map") or result["hints"].get("map"),
                    "agent": (result.get("overview") or {}).get("agent") or result["hints"].get("agent"),
                    "moments": len(result["moments"]),
                    "cost_usd": result["usage"].get("estimated_cost_usd"),
                    "moving_ratio": shots.get("moving_ratio"),
                    "measured": shots.get("measured"),
                    "own_shots": shots.get("own_shots"),
                    "calibrated": shots.get("calibrated"),
                    "validated": shots.get("validated"),
                }
            elif job["kind"] == "pro_ingest":
                result = analyzer.ingest_pro(
                    video, job.get("meta", {}), max_moments=job.get("max_moments"),
                    progress=self._progress(job_id),
                )
                summary = {"added": len(result["added"]), "skipped": result["skipped"]}
                # Pro-VODs werden nach dem Einlesen nicht mehr gebraucht
                video.unlink(missing_ok=True)
            else:
                raise AnalysisError(f"Unbekannter Job-Typ: {job['kind']}")
            self.store.update(job_id, status="done", progress=1.0, stage="Fertig", summary=summary, finished_at=time.time())
        except (AnalysisError, VideoError, CalibrationError) as e:
            self.store.update(job_id, status="error", stage="Fehler", error=str(e))
        except Exception as e:  # noqa: BLE001 – Fehler sollen im UI landen, nicht den Worker killen
            log.error("Job %s fehlgeschlagen:\n%s", job_id, traceback.format_exc())
            self.store.update(job_id, status="error", stage="Fehler", error=f"Unerwarteter Fehler: {e}")

    def _calibrate(self, job_id: str, job: dict, analyzer: Analyzer) -> dict:
        directory = self.store.dir(job_id)
        clips = {label: [directory / name for name in names] for label, names in (job.get("clips") or {}).items()}
        try:
            if job["kind"] == "validation":
                result = validate(clips, analyzer.settings, progress=self._progress(job_id))
            else:
                result = calibrate(clips, analyzer.settings, progress=self._progress(job_id))
                save_calibration(result, analyzer.settings.calibration_path)
            (directory / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        finally:
            # Die Range-Clips werden nach der Auswertung nicht mehr gebraucht
            for paths in clips.values():
                for path in paths:
                    path.unlink(missing_ok=True)
        return {"passed": result["passed"], "failures": len(result["failures"])}
