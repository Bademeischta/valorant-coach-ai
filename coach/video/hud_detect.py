"""Automatische Erkennung der Bildbereiche, die auf eigene Schüsse reagieren.

Direkt nach dem eigenen Schuss zucken Waffenmodell (Rückstoß, Mündungsfeuer) und
Munitionsanzeige – und zwar bei jedem Schuss an derselben Stelle. Die Spielwelt
dagegen ändert sich zufällig (Kamerabewegung). Mittelt man über viele Schussgeräusche,
wie stark jede Bildzelle direkt nach dem Geräusch im Vergleich zu kurz davor springt,
leuchten genau Waffe und Munitionsanzeige auf. So passt die Analyse sich an HUD-Skalierung,
Linkshänder-Waffenmodell oder andere Auflösungen an, ohne dass jemand Kästen einstellen muss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from coach.config import ROI
from coach.video.probe import VideoInfo
from coach.video.shots import (
    CROSSHAIR_ROI,
    GUARD,
    LOOKAHEAD,
    LOOKBACK,
    SAMPLE_INTERVAL,
    SCENE_SIZE,
    Sample,
    _spaced,
    walk_windows,
)

GRID = (64, 36)           # Zellen über das ganze Bild (je 5×5 Pixel bei 320×180)
MAX_EVENTS = 80
MIN_EVENTS = 6
MIN_SCORE = 2.5           # mittleres Sprung-Verhältnis, ab dem ein Bereich als sicher gilt
BOTTOM_BAR = 0.86         # darunter liegt die HUD-Leiste mit der Munitionsanzeige
HEAT_PERCENTILE = 70


@dataclass
class HudDetection:
    weapon_roi: ROI | None
    ammo_roi: ROI | None
    score: float
    events: int
    heat: np.ndarray | None = None

    @property
    def found(self) -> bool:
        return self.weapon_roi is not None or self.ammo_roi is not None

    def to_dict(self) -> dict:
        return {
            "weapon_roi": None if self.weapon_roi is None else [round(float(v), 3) for v in self.weapon_roi],
            "ammo_roi": None if self.ammo_roi is None else [round(float(v), 3) for v in self.ammo_roi],
            "score": round(float(self.score), 2),
            "events": self.events,
        }


def _pooled(diff: np.ndarray) -> np.ndarray:
    return cv2.resize(diff.astype(np.float32), GRID, interpolation=cv2.INTER_AREA)


def spike_map(t: float, samples: list[Sample]) -> np.ndarray | None:
    """Pro Zelle: größte Änderung direkt nach dem Geräusch / typische Änderung davor."""
    pre = _spaced([s for s in samples if t - LOOKBACK <= s.pts <= t - GUARD], SAMPLE_INTERVAL)[-3:]
    post = [s for s in samples if t - GUARD < s.pts <= t + LOOKAHEAD]
    if len(pre) < 2 or not post:
        return None
    frames = [s.scene for s in pre + post]
    diffs = [_pooled(cv2.absdiff(a, b)) for a, b in zip(frames, frames[1:], strict=False)]
    baseline = np.median(diffs[: len(pre) - 1], axis=0)
    after = np.max(diffs[len(pre) - 1 :], axis=0)
    return np.minimum(after / np.maximum(baseline, 2.0), 12.0)


def _candidate_zone() -> np.ndarray:
    w, h = GRID
    zone = np.zeros((h, w), dtype=bool)
    zone[int(0.35 * h) :, :] = True  # Waffe und HUD liegen in der unteren Bildhälfte
    x0, y0, x1, y1 = CROSSHAIR_ROI   # dynamisches Fadenkreuz springt auch beim Schuss
    zone[int(y0 * h) : int(np.ceil(y1 * h)), int(x0 * w) : int(np.ceil(x1 * w))] = False
    return zone


def _roi_from_box(x: int, y: int, bw: int, bh: int, pad: int = 1) -> ROI:
    w, h = GRID
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
    return (x0 / w, y0 / h, x1 / w, y1 / h)


def regions_from_heat(heat: np.ndarray, events: int) -> HudDetection:
    zone = _candidate_zone()
    background = float(np.median(heat[zone]))
    threshold = max(2.0, 2.0 * background)
    binary = ((heat >= threshold) & zone).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))  # Ziffern zusammenfassen
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    blobs = []
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if area < 3:
            continue
        score = float(heat[labels == i].mean())
        blobs.append({"box": (x, y, bw, bh), "area": int(area), "score": score, "cy": centroids[i][1] / GRID[1]})
    blobs = [b for b in blobs if b["score"] >= MIN_SCORE]
    if not blobs:
        return HudDetection(None, None, 0.0, events, heat)

    in_bar = [b for b in blobs if b["cy"] >= BOTTOM_BAR]
    above = [b for b in blobs if b["cy"] < BOTTOM_BAR]
    weapon = max(above, key=lambda b: b["area"] * b["score"]) if above else None
    ammo = max(in_bar, key=lambda b: b["score"]) if in_bar else None
    return HudDetection(
        weapon_roi=_roi_from_box(*weapon["box"]) if weapon else None,
        ammo_roi=_roi_from_box(*ammo["box"]) if ammo else None,
        score=max(b["score"] for b in [weapon, ammo] if b),
        events=events,
        heat=heat,
    )


def detect_hud_regions(
    info: VideoInfo, candidates: list[float], progress: Callable[[float], None] | None = None,
) -> HudDetection:
    """Sucht die auf Schüsse reagierenden Bereiche anhand einer Stichprobe der Schussgeräusche."""
    if not candidates:
        return HudDetection(None, None, 0.0, 0)
    times = sorted(candidates)
    if len(times) > MAX_EVENTS:  # gleichmäßig über das Video verteilt
        times = [times[int(i)] for i in np.linspace(0, len(times) - 1, MAX_EVENTS)]
    maps: list[np.ndarray] = []

    def make_sample(pts: float, frame: np.ndarray) -> Sample:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return Sample(pts=pts, scene=cv2.resize(gray, SCENE_SIZE, interpolation=cv2.INTER_AREA))

    def on_window(_: int, t: float, samples: list[Sample]) -> None:
        m = spike_map(t, samples)
        if m is not None:
            maps.append(m)

    walk_windows(info, times, make_sample, on_window, progress=progress)
    if len(maps) < MIN_EVENTS:
        return HudDetection(None, None, 0.0, len(maps))
    # 70. Perzentil statt Mittelwert: robust, auch wenn nur ein Teil der Geräusche eigene Schüsse sind
    return regions_from_heat(np.percentile(np.stack(maps), HEAT_PERCENTILE, axis=0), len(maps))
