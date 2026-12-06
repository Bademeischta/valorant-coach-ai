"""Analyse-Pipeline: Video → Signale → Schlüsselmomente → KI-Analyse → Coaching-Report."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

from coach import __version__
from coach.config import Settings, get_settings
from coach.llm import prompts, schemas
from coach.llm.backend import LLMBackend, LLMError, LLMRequest, Usage, make_backend
from coach.local_coaching import find_reference, summarize
from coach.local_model import LocalModel, sample_times
from coach.pro_library import ProLibrary
from coach.video.audio import analyze_audio
from coach.video.frames import (
    contact_sheet,
    encode_jpeg,
    evenly_spaced,
    extract_frames,
    fmt_time,
    last_sample_time,
    minimap_crop,
    resize_width,
)
from coach.video.hud import find_killfeed_events
from coach.video.metrics import shot_metrics
from coach.video.moments import Moment, build_moments
from coach.video.probe import VideoInfo, probe_video
from coach.video.shots import load_thresholds

log = logging.getLogger(__name__)

ProgressFn = Callable[[float, str], None]


class AnalysisError(RuntimeError):
    """Analyse abgebrochen (Text ist für Nutzer gedacht)."""


def _noop(_: float, __: str) -> None:
    pass


def _clamp(v: int | None, lo: int, hi: int) -> int | None:
    if v is None:
        return None
    return max(lo, min(hi, int(v)))


class Analyzer:
    def __init__(
        self,
        settings: Settings | None = None,
        backend: LLMBackend | None = None,
        library: ProLibrary | None = None,
    ):
        self.settings = settings or get_settings()
        self.backend = backend
        if self.backend is None and self.settings.llm_backend != "local":
            self.backend = make_backend(self.settings)
        self.library = library or ProLibrary(self.settings.pro_dir)

    # ------------------------------------------------------------------ Signale
    def detect_moments(self, info: VideoInfo, progress: ProgressFn = _noop, max_moments: int | None = None) -> list[Moment]:
        moments, _, _ = self._detect_signals(info, progress, max_moments)
        return moments

    def _detect_signals(
        self,
        info: VideoInfo,
        progress: ProgressFn,
        max_moments: int | None = None,
        shot_task: Callable[[list[float], Callable[[float], None]], dict] | None = None,
    ) -> tuple[list[Moment], list[float], dict | None]:
        """Ton (schnell) zuerst, danach Killfeed-Scan und – falls gewünscht – Schussanalyse parallel."""
        s = self.settings
        progress(0.03, "Lese Tonspur …")
        audio = analyze_audio(info.path) if info.has_audio else None
        clusters = audio.clusters if audio else []
        candidates = audio.shot_candidates(s.max_shot_candidates) if audio else []
        span = 0.84 if shot_task else 0.21
        fractions: dict[str, float] = {"kf": 0.0, **({"shots": 0.0} if shot_task else {})}
        lock = threading.Lock()

        def update(key: str, fraction: float) -> None:
            with lock:
                fractions[key] = fraction
                overall = sum(fractions.values()) / len(fractions)
                if shot_task:
                    stage = (f"Scanne Video: Killfeed {int(fractions['kf'] * 100)} % · "
                             f"Schüsse {int(fractions['shots'] * 100)} %")
                else:
                    stage = f"Scanne Video nach Gefechten … {int(overall * 100)} %"
            progress(0.04 + span * overall, stage)

        with ThreadPoolExecutor(max_workers=2) as pool:
            kf_f = pool.submit(
                find_killfeed_events, info.path, s.killfeed_roi, s.killfeed_ref_roi, s.killfeed_fps,
                (info.width, info.height), info.duration, lambda f: update("kf", f),
            )
            shots_f = pool.submit(shot_task, candidates, lambda f: update("shots", f)) if shot_task else None
            kills = kf_f.result()
            shots = shots_f.result() if shots_f else None
        log.info("Signale: %d Audio-Cluster, %d Schusskandidaten, %d Killfeed-Ereignisse",
                 len(clusters), len(candidates), len(kills))
        moments = build_moments(
            info.duration, clusters, kills,
            max_moments=max_moments or s.max_moments,
            min_moments=s.min_moments,
            max_len=s.max_moment_seconds,
        )
        return moments, candidates, shots

    # ---------------------------------------------------------------- Überblick
    def _overview(self, info: VideoInfo, hints: dict, usage: Usage) -> dict:
        if self.backend is None:
            return {
                "is_valorant": None, "map": hints.get("map", "unbekannt"),
                "agent": hints.get("agent", "unbekannt"), "game_mode": "unbekannt",
                "final_score": "unbekannt", "rounds": [],
            }
        s = self.settings
        n = int(min(s.overview_max_frames, max(4, info.duration // s.overview_min_interval)))
        margin = min(2.0, info.duration * 0.05)
        end = min(info.duration - margin, last_sample_time(info))
        times = evenly_spaced(min(margin, end), end, n)
        frames = extract_frames(info.path, times)
        sheets: list[tuple[bytes, str]] = []
        for i in range(0, len(frames), 16):
            chunk_t = times[i : i + 16]
            sheet = contact_sheet(frames[i : i + 16], [fmt_time(t) for t in chunk_t])
            label = f"Kontaktbogen {i // 16 + 1}: {fmt_time(chunk_t[0])}–{fmt_time(chunk_t[-1])}"
            sheets.append((encode_jpeg(sheet, 80), label))
        req = LLMRequest(
            task="overview",
            system=prompts.system_blocks(prompts.OVERVIEW_TASK),
            content=prompts.overview_content(sheets, hints, info.duration),
            output_model=schemas.MatchOverview,
            effort=s.effort_overview,
            meta={"hints": hints},
        )
        result, u = self.backend.run(req)
        usage.add(u)
        overview = result.model_dump()
        # Angaben des Spielers haben Vorrang
        for key in ("map", "agent"):
            if hints.get(key):
                overview[key] = hints[key]
        return overview

    # ------------------------------------------------------------ Momente/Frames
    def _moment_frames(self, info: VideoInfo, moment: Moment, frames_dir: Path, prefix: str) -> tuple[list[tuple[bytes, float]], bytes | None, list[dict]]:
        s = self.settings
        end = min(moment.end, last_sample_time(info))
        if self.backend is None:
            times = [min(t, end) for t in sample_times(moment.start, moment.end)]
        else:
            times = evenly_spaced(min(moment.start, end), end, s.frames_per_moment)
        full = extract_frames(info.path, times)
        jpegs: list[tuple[bytes, float]] = []
        files: list[dict] = []
        for i, (img, t) in enumerate(zip(full, times, strict=True), start=1):
            jpeg = encode_jpeg(resize_width(img, s.frame_width))
            name = f"{prefix}_f{i}.jpg"
            (frames_dir / name).write_bytes(jpeg)
            jpegs.append((jpeg, t))
            files.append({"file": name, "t": t})
        peak_i = min(range(len(times)), key=lambda i: abs(times[i] - moment.peak))
        minimap = None
        if self.backend is not None and info.aspect > 1.5:
            minimap = encode_jpeg(minimap_crop(full[peak_i], s.minimap_roi))
        return jpegs, minimap, files

    def _analyze_moment(
        self, info: VideoInfo, moment: Moment, frames_dir: Path, overview: dict | None,
        hints: dict, tone: str | None, usage: Usage, local_model: LocalModel | None,
    ) -> dict:
        s = self.settings
        md = moment.to_dict()
        jpegs, minimap, files = self._moment_frames(info, moment, frames_dir, f"m{moment.index:02d}")
        md["frames"] = files
        if self.backend is None:
            md["analysis"] = None
            if local_model is not None:
                match = find_reference(local_model, [jpeg for jpeg, _ in jpegs])
                if match is not None:
                    md["model_match"] = match
            return md

        map_name = (overview or {}).get("map") or hints.get("map")
        agent = (overview or {}).get("agent") or hints.get("agent")
        refs = self.library.retrieve(map_name, agent, k=s.pro_refs_per_moment)
        md["pro_refs"] = [r["id"] for r in refs]
        req = LLMRequest(
            task="moment",
            system=prompts.system_blocks(prompts.MOMENT_TASK),
            content=prompts.moment_content(
                md, jpegs, minimap, overview, hints, [ProLibrary.format_ref(r) for r in refs], tone
            ),
            output_model=schemas.MomentAnalysis,
            effort=s.effort_moment,
            meta={"index": moment.index},
        )
        try:
            result, u = self.backend.run(req)
            usage.add(u)
            a = result.model_dump()
            a["key_frame_index"] = _clamp(a.get("key_frame_index"), 1, len(files))
            for r in a.get("ratings", []):
                r["score"] = _clamp(r.get("score"), 1, 10)
            for m in a.get("mistakes", []):
                if m.get("frame_index") is not None:
                    m["frame_index"] = _clamp(m["frame_index"], 1, len(files))
            md["analysis"] = a
        except LLMError as e:
            md["analysis"] = None
            md["error"] = str(e)
        return md

    # ------------------------------------------------------------------ Report
    def _report(
        self, overview: dict | None, moments: list[dict], hints: dict, tone: str | None,
        history: list[dict], usage: Usage,
    ) -> dict:
        s = self.settings
        analyzed = [m for m in moments if m.get("analysis")]
        situations = [
            m["analysis"]["situation_type"] for m in analyzed if m["analysis"].get("mistakes")
        ]
        top_situations = [st for st, _ in Counter(situations).most_common(3)]
        refs = self.library.retrieve(
            (overview or {}).get("map") or hints.get("map"),
            (overview or {}).get("agent") or hints.get("agent"),
            situation_types=top_situations,
            k=s.pro_refs_for_report,
        )
        req = LLMRequest(
            task="report",
            system=prompts.system_blocks(prompts.REPORT_TASK),
            content=prompts.report_content(
                overview, moments, hints, history if s.include_history else [],
                [ProLibrary.format_ref(r) for r in refs], tone,
            ),
            output_model=schemas.CoachingReport,
            effort=s.effort_report,
            max_tokens=32000,
        )
        result, u = self.backend.run(req)
        usage.add(u)
        report = result.model_dump()
        valid = {m["index"] for m in analyzed}
        report["overall_score"] = _clamp(report["overall_score"], 1, 100)
        for c in report["category_scores"]:
            c["score"] = _clamp(c["score"], 1, 10)
        for item in report["strengths"] + report["weaknesses"]:
            item["evidence_moments"] = sorted({i for i in item["evidence_moments"] if i in valid})
        report["weaknesses"].sort(key=lambda w: w.get("priority", 99))
        for d in report["training_plan"]:
            d["duration_min"] = _clamp(d["duration_min"], 1, 120)
        report["next_match_focus"] = report["next_match_focus"][:3]
        report["pro_refs"] = [r["id"] for r in refs]
        return report

    # ------------------------------------------------------------- Öffentlich
    def analyze(
        self,
        video_path: str | Path,
        out_dir: str | Path,
        hints: dict | None = None,
        tone: str | None = "direkt",
        history: list[dict] | None = None,
        progress: ProgressFn = _noop,
        shot_history: list[dict] | None = None,
    ) -> dict:
        hints = {k: v for k, v in (hints or {}).items() if v}
        local_model = None
        reference_error = None
        if self.backend is None:
            try:
                local_model = LocalModel.load(self.settings.local_model_path)
            except FileNotFoundError:
                pass
            except (OSError, ValueError) as e:
                log.warning("Experimentelle Referenzen konnten nicht geladen werden: %s", e)
                reference_error = "Die optionale Modelldatei für Referenzen konnte nicht geladen werden."
        out_dir = Path(out_dir)
        frames_dir = out_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        usage = Usage()
        started = time.time()

        progress(0.01, "Lese Video …")
        info = probe_video(video_path)
        if info.duration < 2:
            raise AnalysisError("Das Video ist zu kurz für eine Analyse.")

        local = self.backend is None
        shot_task = None
        if local:
            thresholds, calibrated = load_thresholds(self.settings.calibration_path)

            def shot_task(candidates: list[float], prog: Callable[[float], None]) -> dict:
                return shot_metrics(
                    info, candidates, self.settings, thresholds, calibrated,
                    thumbnail_dir=frames_dir, progress=prog, hud_preview=frames_dir / "hud.jpg",
                )

        moments, _, shots = self._detect_signals(info, progress, shot_task=shot_task)
        if not local:
            progress(0.26, f"{len(moments)} Schlüsselmomente gefunden. Erstelle Match-Überblick …")

        overview: dict | None = None
        try:
            overview = self._overview(info, hints, usage)
        except LLMError as e:
            log.warning("Überblick fehlgeschlagen: %s", e)
        if overview is not None and overview.get("is_valorant") is False:
            raise AnalysisError(
                "Das Video sieht nicht nach Valorant-Gameplay aus. Bitte eine Aufnahme aus Valorant hochladen."
            )

        results: list[dict] = []
        total = len(moments)

        base, width = (0.88, 0.08) if local else (0.35, 0.53)

        def tick(done: int) -> None:
            progress(base + width * done / max(1, total), f"Analysiere Momente … {done}/{total}")

        tick(0)
        if moments:
            results.append(self._analyze_moment(info, moments[0], frames_dir, overview, hints, tone, usage, local_model))
            tick(1)
            with ThreadPoolExecutor(max_workers=max(1, self.settings.llm_concurrency)) as pool:
                futures = [
                    pool.submit(self._analyze_moment, info, m, frames_dir, overview, hints, tone, usage, local_model)
                    for m in moments[1:]
                ]
                for n, fut in enumerate(as_completed(futures), start=2):
                    results.append(fut.result())
                    tick(n)
        results.sort(key=lambda m: m["index"])

        analyzed = [m for m in results if m.get("analysis")]
        if self.backend is not None and not analyzed:
            first_error = next((m.get("error") for m in results if m.get("error")), None)
            raise AnalysisError(first_error or "Es konnte kein Moment analysiert werden.")

        progress(0.96 if local else 0.9, "Erstelle Report …")
        if shots is not None:
            report = summarize(shots, results, shot_history or []).model_dump()
        else:
            try:
                report = self._report(overview, results, hints, tone, history or [], usage)
            except LLMError as e:
                raise AnalysisError(f"Report konnte nicht erstellt werden: {e}") from e

        result = {
            "version": __version__,
            "backend": self.backend.name if self.backend is not None else "local",
            "model": self.settings.local_model_path.name if local_model is not None else None,
            "video": {
                "duration": info.duration, "width": info.width, "height": info.height,
                "fps": info.fps, "has_audio": info.has_audio,
            },
            "hints": hints,
            "tone": tone,
            "overview": overview,
            "moments": results,
            "report": report,
            "usage": usage.to_dict(self.settings),
            "elapsed_s": round(time.time() - started, 1),
        }
        if shots is not None:
            result["metrics"] = {"shots": shots}
        if reference_error is not None:
            result["reference_error"] = reference_error
        (out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        progress(1.0, "Fertig")
        return result

    def ingest_pro(
        self,
        video_path: str | Path,
        meta: dict,
        max_moments: int | None = None,
        progress: ProgressFn = _noop,
    ) -> dict:
        """Zerlegt einen Pro-VOD in Momente und speichert annotierte Referenzen."""
        meta = {k: v for k, v in meta.items() if v}
        usage = Usage()
        progress(0.01, "Lese Pro-VOD …")
        info = probe_video(video_path)
        moments = self.detect_moments(info, progress, max_moments=max_moments)
        progress(0.3, f"{len(moments)} Momente gefunden. Annotiere …")
        added: list[str] = []
        skipped = 0
        errors: list[str] = []
        tmp_dir = Path(video_path).parent / "_pro_frames"
        tmp_dir.mkdir(exist_ok=True)

        def work(m: Moment) -> tuple[Moment, object, list[tuple[bytes, float]], str | None]:
            jpegs, _, _ = self._moment_frames(info, m, tmp_dir, f"p{m.index:02d}")
            req = LLMRequest(
                task="pro",
                system=prompts.system_blocks(prompts.PRO_TASK),
                content=prompts.pro_content(m.to_dict(), jpegs, meta),
                output_model=schemas.ProAnnotation,
                effort=self.settings.effort_moment,
                meta={"hints": meta, "index": m.index},
            )
            try:
                ann, u = self.backend.run(req)
                usage.add(u)
                return m, ann, jpegs, None
            except LLMError as e:
                return m, None, jpegs, str(e)

        with ThreadPoolExecutor(max_workers=max(1, self.settings.llm_concurrency)) as pool:
            futures = [pool.submit(work, m) for m in moments]
            for n, fut in enumerate(as_completed(futures), start=1):
                m, ann, jpegs, err = fut.result()
                progress(0.3 + 0.68 * n / max(1, len(moments)), f"Annotiere Pro-Momente … {n}/{len(moments)}")
                if err:
                    errors.append(err)
                    continue
                a = ann.model_dump()  # type: ignore[union-attr]
                if not a["is_useful_reference"]:
                    skipped += 1
                    continue
                kf = _clamp(a["key_frame_index"], 1, len(jpegs)) or 1
                a["key_frame_index"] = kf
                ref_id = self.library.add(
                    {
                        "meta": meta,
                        "source": Path(video_path).name,
                        "time": {"start": m.start, "end": m.end},
                        "annotation": a,
                    },
                    jpegs[kf - 1][0],
                )
                added.append(ref_id)
        for f in tmp_dir.glob("*.jpg"):
            f.unlink()
        tmp_dir.rmdir()
        if not added and errors:
            raise AnalysisError(errors[0])
        progress(1.0, "Fertig")
        return {
            "added": added,
            "skipped": skipped,
            "errors": errors[:5],
            "usage": usage.to_dict(self.settings),
        }
