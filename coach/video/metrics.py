"""Messwerte für fertig aufgezeichnete POV-Videos."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from coach.config import Settings
from coach.video.geometry import valorant_hfov
from coach.video.hud_detect import prepare_setup
from coach.video.hud_overlay import save_hud_overlay
from coach.video.probe import VideoError, VideoInfo
from coach.video.shots import (
    BURST_GAP,
    RECOIL_SETTLE,
    CalibrationState,
    Thresholds,
    analyze_shots,
    classify_movement,
    mark_follow_ups,
    recoil_thresholds,
)

MAX_EVENTS = 500
DIRECTIONS = ("lateral", "forward", "vertical", "diagonal")
MIN_READABLE = 0.2  # darunter gilt die Munitionsanzeige im Video als unlesbar


def _shot_type(size: int) -> str:
    return "tap" if size == 1 else "burst" if size <= 4 else "spray"


def settle_after_recoil(own: list[dict], thr: Thresholds) -> None:
    """Folgeschüsse (kurz nach dem vorigen eigenen Schuss): kein Waffen-Wippen, und "in Bewegung"
    erst mit deutlichem Abstand zur Schwelle – der Rückstoß allein erzeugt schon etwas Parallaxe."""
    mark_follow_ups(own)
    strict = recoil_thresholds(thr)
    previous = float("-inf")
    for e in own:
        since = e["time"] - previous
        previous = e["time"]
        if e.get("follow_up"):
            rule = strict                     # Folgeschuss derselben Salve
        elif since <= RECOIL_SETTLE and e.get("viewmodel") is not None:
            rule = thr                        # Waffe wackelt noch: nur die Bildbewegung zählt
        else:
            continue
        movement = classify_movement(e.get("translation_dps"), None, rule, e.get("rotation_dps"))
        if movement != e["movement"]:
            e["movement"] = movement
            if movement != "moving":
                e["direction"] = None


def group_shots(events: list[dict]) -> list[dict]:
    """Bildet Salven aus bestätigten eigenen Schüssen. Unbestätigte Geräusche werden NICHT
    nachträglich zu eigenen Schüssen – jede Kugel muss ihre eigene Munitionsänderung haben."""
    own = sorted((e for e in events if e["own"]), key=lambda e: e["time"])
    groups: list[list[dict]] = []
    for e in own:
        if groups and e["time"] - groups[-1][-1]["time"] <= BURST_GAP:
            groups[-1].append(e)
        else:
            groups.append([e])
    for gid, group in enumerate(groups):
        for k, e in enumerate(group):
            e["group"] = gid
            e["shot_type"] = _shot_type(len(group))
            e["first"] = k == 0
    return own


def shot_metrics(
    info: VideoInfo,
    candidates: list[float],
    settings: Settings,
    calibration: CalibrationState | Thresholds | None = None,
    thumbnail_dir: Path | None = None,
    progress: Callable[[float], None] | None = None,
    hud_preview: Path | None = None,
) -> dict:
    """Schüsse in Bewegung: nur per Munition bestätigte eigene Schüsse, Bewegung direkt davor."""
    if isinstance(calibration, Thresholds):
        calibration = CalibrationState(thresholds=calibration)
    state = calibration or CalibrationState()
    thr = state.thresholds
    report = progress or (lambda _f: None)
    events: list[dict] = []
    steps = []
    readable_ratio = 0.0
    av_offset = 0.0
    setup = diagnostics = None
    if info.has_audio and candidates:
        setup, diagnostics = prepare_setup(info, candidates, settings, state.hfov_deg,
                                           progress=lambda f: report(0.2 * f))
        matching = state.for_aspect(setup.geometry.aspect)
        if matching is not state:  # anderes Format als bei der Kalibrierung
            state, thr = matching, matching.thresholds
            if setup.sources.get("hfov") == "calibration":
                setup.hfov_deg, setup.sources["hfov"] = valorant_hfov(setup.geometry.aspect, settings.hfov_deg), "valorant"
        analysis = analyze_shots(info, candidates, setup, thr, own_mode=settings.own_shot_mode,
                                 thumbnail_dir=thumbnail_dir, progress=lambda f: report(0.2 + 0.8 * f))
        events, steps, readable_ratio = analysis.events, analysis.steps, analysis.readable_ratio
        av_offset = analysis.av_offset
    report(1.0)
    own = group_shots(events)
    settle_after_recoil(own, thr)

    preview_name = None
    if hud_preview is not None and setup is not None:
        t = max(0.0, own[0]["time"] - 0.1) if own else info.duration / 2
        try:
            save_hud_overlay(info.path, t, settings, hud_preview, setup, diagnostics.get("heat"))
            preview_name = hud_preview.name
        except VideoError:
            preview_name = None

    known = [e for e in own if e["movement"] != "unclear"]
    moving = [e for e in known if e["movement"] == "moving"]
    firsts = [e for e in known if e.get("first")]
    first_moving = sum(1 for e in firsts if e["movement"] == "moving")
    groups = {e["group"]: e for e in own if e.get("first")}
    stops = [e["stopped_ms"] for e in known if e["movement"] == "still" and e.get("stopped_ms") is not None]
    ammo_mode = settings.own_shot_mode != "spike"
    if not info.has_audio:
        status = "no_audio"
    elif not events:
        status = "no_candidates"
    elif ammo_mode and readable_ratio < MIN_READABLE:
        status = "ammo_unreadable"
    elif not own:
        status = "no_own_shots"
    elif not known:
        status = "unmeasurable"
    else:
        status = "ok"
    return {
        "version": 4,
        "status": status,
        "experimental": not state.validated,
        "calibrated": state.calibrated,
        "validated": state.validated,
        "calibration_note": state.reason,
        "own_mode": settings.own_shot_mode,
        "thresholds": thr.to_dict(),
        "setup": None if setup is None else {
            "geometry": setup.geometry.to_dict(),
            "hfov_deg": round(setup.hfov_deg, 1),
            "sources": setup.sources,
            "weapon_roi": [round(float(v), 3) for v in setup.weapon_roi],
            "ammo_roi": [round(float(v), 3) for v in setup.ammo_roi],
            "ammo_votes": diagnostics.get("ammo_votes"),
            "static_fraction": diagnostics.get("static_fraction"),
            "av_offset_ms": round(av_offset * 1000),
            "preview": preview_name,
        },
        "ammo": {
            "readable_ratio": round(readable_ratio, 3),
            "shot_steps": sum(1 for s in steps if s.kind == "shot"),
            "reloads": sum(1 for s in steps if s.kind == "reload"),
            "switches": sum(1 for s in steps if s.kind == "switch"),
        },
        "candidates": len(events),
        "own_shots": len(own),
        "reload_sounds": sum(1 for e in events if e.get("ammo_change") == "reload"),
        "other_sounds": sum(1 for e in events if e["own"] is False),
        "unverified": sum(1 for e in events if e["own"] is None),
        "measured": len(known),
        "moving": len(moving),
        "still": len(known) - len(moving),
        "unclear": len(own) - len(known),
        "moving_ratio": len(moving) / len(known) if known else None,
        "first_measured": len(firsts),
        "first_moving": first_moving,
        "first_moving_ratio": first_moving / len(firsts) if firsts else None,
        "median_stop_ms": sorted(stops)[len(stops) // 2] if stops else None,
        "flicks": sum(1 for e in own if e["flick"]),
        "directions": {
            **{d: sum(1 for e in moving if e.get("direction") == d) for d in DIRECTIONS},
            "unknown": sum(1 for e in moving if e.get("direction") is None),
        },
        "shot_groups": {
            t: sum(1 for g in groups.values() if g["shot_type"] == t) for t in ("tap", "burst", "spray")
        },
        "sprays_started_moving": sum(
            1 for g in groups.values() if g["shot_type"] != "tap" and g["movement"] == "moving"
        ),
        "events": own[:MAX_EVENTS],
    }
