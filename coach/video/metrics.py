"""Messwerte für fertig aufgezeichnete POV-Videos."""

from __future__ import annotations

from coach.config import Settings
from coach.video.probe import VideoInfo
from coach.video.shots import Thresholds, analyze_shots

MAX_EVENTS = 500


def shot_metrics(
    info: VideoInfo,
    candidates: list[float],
    settings: Settings,
    thresholds: Thresholds | None = None,
    calibrated: bool = False,
) -> dict:
    """Schüsse in Bewegung: nur eigene Schüsse, Bewegung kurz davor, Flicks getrennt gezählt."""
    thr = thresholds or Thresholds()
    events = []
    if info.has_audio and candidates:
        events = analyze_shots(
            info, candidates,
            weapon_roi=settings.weapon_roi, ammo_roi=settings.ammo_roi,
            minimap_roi=settings.minimap_roi, killfeed_roi=settings.killfeed_roi,
            hfov_deg=settings.hfov_deg, thresholds=thr,
        )
    own = [e for e in events if e["own"]]
    known = [e for e in own if e["movement"] != "unclear"]
    moving = sum(1 for e in known if e["movement"] == "moving")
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
        "version": 2,
        "status": status,
        "calibrated": calibrated,
        "thresholds": thr.to_dict(),
        "candidates": len(events),
        "own_shots": len(own),
        "other_sounds": sum(1 for e in events if e["own"] is False),
        "unverified": sum(1 for e in events if e["own"] is None),
        "measured": len(known),
        "moving": moving,
        "still": len(known) - moving,
        "unclear": len(own) - len(known),
        "moving_ratio": moving / len(known) if known else None,
        "flicks": sum(1 for e in own if e["flick"]),
        "events": own[:MAX_EVENTS],
    }
