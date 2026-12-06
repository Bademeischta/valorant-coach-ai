"""Messwerte für fertig aufgezeichnete POV-Videos."""

from __future__ import annotations

from collections import Counter

from coach.video.probe import VideoInfo
from coach.video.shot_motion import measure_shot_motion


def shot_motion_metrics(info: VideoInfo, onset_times: list[float]) -> dict:
    events = measure_shot_motion(info, onset_times) if onset_times else []
    counts = Counter(event["state"] for event in events)
    measured = counts["high"] + counts["low"]
    if not info.has_audio:
        status = "no_audio"
    elif not events:
        status = "no_candidates"
    elif not measured:
        status = "unmeasurable"
    else:
        status = "ok"
    return {
        "version": 1,
        "status": status,
        "candidates": len(events),
        "measured": measured,
        "high": counts["high"],
        "low": counts["low"],
        "unknown": counts["unknown"],
        "high_ratio": counts["high"] / measured if measured else None,
        "events": events,
    }
