"""Messwerte für fertig aufgezeichnete POV-Videos."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from coach.config import Settings
from coach.video.hud_detect import HudDetection, detect_hud_regions
from coach.video.hud_overlay import save_hud_overlay
from coach.video.probe import VideoError, VideoInfo
from coach.video.shots import Thresholds, analyze_shots, classify_movement

MAX_EVENTS = 500
# Schüsse mit höchstens diesem Abstand gehören zu einer Salve (Vandal ~0,10 s, Phantom ~0,09 s)
BURST_GAP = 0.22
# So lange wackelt die Waffe nach einem Schuss vom Rückstoß – Waffen-Wippen ist dann kein Laufsignal
RECOIL_SETTLE = 0.4
DIRECTIONS = ("lateral", "forward", "vertical", "diagonal")


def _shot_type(size: int) -> str:
    return "tap" if size == 1 else "burst" if size <= 4 else "spray"


def ignore_bob_after_recoil(own: list[dict], thr: Thresholds) -> None:
    """Direkt nach einem eigenen Schuss zählt nur die Bildbewegung, nicht das Waffen-Wippen."""
    previous = float("-inf")
    for e in own:
        if e["time"] - previous <= RECOIL_SETTLE and e.get("viewmodel") is not None:
            movement = classify_movement(e.get("translation_dps"), None, thr)
            if movement != e["movement"]:
                e["movement"] = movement
                if movement != "moving":
                    e["direction"] = None
        previous = e["time"]


def group_shots(events: list[dict]) -> list[dict]:
    """Ergänzt Salven: Mitten im Spray verdeckt der Rückstoß des vorigen Schusses den nächsten,
    deshalb zählen Geräusche direkt nach einem eigenen Schuss mit. Danach Gruppen bilden."""
    ordered = sorted(events, key=lambda e: e["time"])
    last_own = float("-inf")
    for e in ordered:
        if not e["own"] and e["time"] - last_own <= BURST_GAP:
            e["own"] = True
            e["own_source"] = "salve"
        if e["own"]:
            last_own = e["time"]
    own = [e for e in ordered if e["own"]]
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
    thresholds: Thresholds | None = None,
    calibrated: bool = False,
    thumbnail_dir: Path | None = None,
    progress: Callable[[float], None] | None = None,
    hud_preview: Path | None = None,
) -> dict:
    """Schüsse in Bewegung: nur eigene Schüsse, Bewegung kurz davor, Flicks getrennt gezählt."""
    thr = thresholds or Thresholds()
    report = progress or (lambda _f: None)
    events: list[dict] = []
    hud = HudDetection(None, None, 0.0, 0)
    weapon_roi, ammo_roi = settings.weapon_roi, settings.ammo_roi
    if info.has_audio and candidates:
        if settings.auto_hud:
            hud = detect_hud_regions(info, candidates, progress=lambda f: report(0.15 * f))
            weapon_roi = hud.weapon_roi or weapon_roi
            ammo_roi = hud.ammo_roi or ammo_roi
        events = analyze_shots(
            info, candidates,
            weapon_roi=weapon_roi, ammo_roi=ammo_roi,
            minimap_roi=settings.minimap_roi, killfeed_roi=settings.killfeed_roi,
            hfov_deg=settings.hfov_deg, thresholds=thr, thumbnail_dir=thumbnail_dir,
            progress=lambda f: report(0.15 + 0.85 * f),
        )
    report(1.0)
    own = group_shots(events)
    ignore_bob_after_recoil(own, thr)
    if hud_preview is not None and info.width:
        # Frame kurz vor dem ersten eigenen Schuss zeigt Waffe und Munitionsanzeige
        t = max(0.0, own[0]["time"] - 0.1) if own else info.duration / 2
        try:
            save_hud_overlay(info.path, t, settings, hud_preview, weapon_roi, ammo_roi, hud.heat)
        except VideoError:
            hud_preview = None
    known = [e for e in own if e["movement"] != "unclear"]
    moving = [e for e in known if e["movement"] == "moving"]
    firsts = [e for e in known if e.get("first")]
    first_moving = sum(1 for e in firsts if e["movement"] == "moving")
    groups = {e["group"]: e for e in own if e.get("first")}
    if not info.has_audio:
        status = "no_audio"
    elif not events:
        status = "no_candidates"
    elif not own:
        status = "no_own_shots"
    elif not known:
        status = "unmeasurable"
    else:
        status = "ok"
    return {
        "version": 3,
        "status": status,
        "calibrated": calibrated,
        "thresholds": thr.to_dict(),
        "hud": {
            **hud.to_dict(),
            "source": "auto" if hud.found else "config",
            "weapon_roi_used": [round(float(v), 3) for v in weapon_roi],
            "ammo_roi_used": [round(float(v), 3) for v in ammo_roi],
            "preview": hud_preview.name if hud_preview is not None and hud_preview.exists() else None,
        },
        "candidates": len(events),
        "own_shots": len(own),
        "from_salvo": sum(1 for e in own if e.get("own_source") == "salve"),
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
