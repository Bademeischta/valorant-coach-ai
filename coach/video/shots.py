"""Schussanalyse für fertige POV-Aufnahmen.

Für jeden akustischen Schusskandidaten werden die Frames kurz davor und kurz danach
ausgewertet:

* **Kameradrehung (Maus):** Getrackte Bildpunkte werden über das bekannte Sichtfeld in
  Sichtstrahlen umgerechnet. Eine reine Drehung bildet alle Strahlen mit derselben
  Rotation ab, egal wie weit die Objekte entfernt sind (Kabsch-Fit).
* **Körperbewegung (WASD/Sprung):** Was die Rotation nicht erklärt, ist Parallaxe – nahe
  Objekte ziehen schneller vorbei als ferne – oder Expansion beim Vorwärtslaufen. Dieser
  Rest ist das Bewegungssignal. Zusätzlich wird das Wippen des Waffenmodells gemessen.
* **Eigener Schuss:** Rückstoß/Mündungsfeuer im Waffenbereich und die Munitionsanzeige
  ändern sich sprunghaft direkt nach dem eigenen Schuss, bei Gegnerschüssen nicht.

Alle Schwellen sind Heuristiken und lassen sich mit Range-Aufnahmen kalibrieren
(`python -m coach calibrate`).
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass, fields
from math import isfinite
from pathlib import Path
from typing import Callable, Literal

import cv2
import numpy as np

from coach.config import ROI
from coach.video.hud import crop_roi
from coach.video.probe import VideoInfo

SCENE_SIZE = (320, 180)
WEAPON_WIDTH = 160
AMMO_WIDTH = 120

LOOKBACK = 0.20       # s vor dem Schuss für die Bewegungsmessung
GUARD = 0.02          # Frames direkt am Schuss nicht für Bewegung nutzen (Rückstoß)
LOOKAHEAD = 0.14      # s nach dem Schuss für die Eigen-Schuss-Erkennung
SAMPLE_INTERVAL = 1 / 30
MAX_PAIR_GAP = 0.085
SEEK_GAP = 8.0
MIN_TRACKS = 12
WEAPON_FLOOR = 1.5    # Grauwert-Rauschboden für Änderungen im Waffenbereich
AMMO_FLOOR = 1.0

# Zusätzliche, feste Ausschlüsse (normiert): Fadenkreuz in der Mitte, untere HUD-Leiste
CROSSHAIR_ROI: ROI = (0.44, 0.40, 0.56, 0.60)
BOTTOM_HUD_ROI: ROI = (0.0, 0.86, 1.0, 1.0)
# Anteil der Punkte mit dem größten Rest, der als Parallaxe zählt. Nahe Geometrie (Boden,
# Kisten) ist oft nur ein kleiner Teil der Punkte, deshalb ein hohes Perzentil.
TRANSLATION_PERCENTILE = 85

Movement = Literal["moving", "still", "unclear"]


# --------------------------------------------------------------------------
# Schwellen (Standard oder aus der Kalibrierung)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Thresholds:
    # Parallaxe-Rest nach Abzug der Drehung, in Grad pro Sekunde
    moving_translation_dps: float = 12.0
    still_translation_dps: float = 6.0
    # Wippen des Waffenmodells in Waffenbereich-Breiten pro Sekunde (nur nach Kalibrierung)
    moving_bob: float | None = None
    still_bob: float | None = None
    # Sprung im Waffen-/Munitionsbereich relativ zum Rauschen davor
    own_shot_score: float = 2.0
    # Kameradrehung, ab der ein Schuss als "nach einem Flick" gilt
    flick_dps: float = 150.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Thresholds":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def load_thresholds(path: Path) -> tuple[Thresholds, bool]:
    """(Schwellen, kalibriert?) – fällt bei fehlender/defekter Datei auf Standardwerte zurück."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return Thresholds.from_dict(data["thresholds"]), True
    except (OSError, ValueError, KeyError, TypeError):
        return Thresholds(), False


# --------------------------------------------------------------------------
# Geometrie: Sichtstrahlen und Rotations-Fit
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    hfov_deg: float

    @property
    def focal(self) -> float:
        return (self.width / 2) / np.tan(np.radians(self.hfov_deg) / 2)

    def bearings(self, points: np.ndarray) -> np.ndarray:
        cx, cy = (self.width - 1) / 2, (self.height - 1) / 2
        rays = np.column_stack([(points[:, 0] - cx) / self.focal, (points[:, 1] - cy) / self.focal, np.ones(len(points))])
        return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def fit_rotation(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Rotation R, die die Sichtstrahlen `before` bestmöglich auf `after` abbildet (Kabsch)."""
    u, _, vt = np.linalg.svd(before.T @ after)
    d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def residual_angles(rotation: np.ndarray, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    cos = np.clip(np.sum((before @ rotation.T) * after, axis=1), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def rotation_angle(rotation: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1.0, 1.0))))


def robust_rotation(before: np.ndarray, after: np.ndarray, keep: float = 0.6, rounds: int = 2):
    """Rotation auf den am besten passenden Punkten (Gegner, Rauschen fallen raus)."""
    rotation = fit_rotation(before, after)
    for _ in range(rounds):
        residuals = residual_angles(rotation, before, after)
        best = np.argsort(residuals)[: max(MIN_TRACKS, int(len(residuals) * keep))]
        rotation = fit_rotation(before[best], after[best])
    return rotation, residual_angles(rotation, before, after)


def scene_mask(rois: list[ROI], size: tuple[int, int] = SCENE_SIZE) -> np.ndarray:
    """Bereich der Spielwelt ohne HUD, Fadenkreuz und Waffenmodell."""
    w, h = size
    mask = np.zeros((h, w), dtype=np.uint8)
    # Der Boden unten im Bild ist meist die nächste Geometrie und zeigt die stärkste Parallaxe
    mask[int(0.12 * h) : int(0.86 * h), int(0.04 * w) : int(0.96 * w)] = 255
    for x0, y0, x1, y1 in [*rois, CROSSHAIR_ROI, BOTTOM_HUD_ROI]:
        mask[int(y0 * h) : int(np.ceil(y1 * h)), int(x0 * w) : int(np.ceil(x1 * w))] = 0
    return mask


@dataclass
class PairMotion:
    rotation_dps: float
    translation_dps: float
    tracks: int
    direction: np.ndarray | None = None  # Laufrichtung (Kamera: x rechts, y unten, z vorne)


def translation_direction(start: np.ndarray, end: np.ndarray, camera: "Camera") -> np.ndarray | None:
    """Laufrichtung (Einheitsvektor) über die Essential-Matrix: Drehung und Bewegung werden
    gemeinsam geschätzt, damit eine Seitbewegung nicht teilweise als Drehung verschluckt wird."""
    if len(start) < 8:
        return None
    pp = ((camera.width - 1) / 2, (camera.height - 1) / 2)
    essential, inliers = cv2.findEssentialMat(start, end, focal=camera.focal, pp=pp,
                                              method=cv2.RANSAC, prob=0.999, threshold=0.75)
    if essential is None or essential.shape != (3, 3) or inliers is None or inliers.sum() < 8:
        return None
    _, _, t, _ = cv2.recoverPose(essential, start, end, focal=camera.focal, pp=pp, mask=inliers)
    t = t.ravel()
    norm = np.linalg.norm(t)
    return t / norm if norm > 0 else None


Direction = Literal["lateral", "forward", "vertical", "diagonal"]


def direction_label(t: np.ndarray | None) -> Direction | None:
    if t is None:
        return None
    x, y, z = np.abs(t)
    if y >= 0.6:
        return "vertical"   # Sprung, Fall
    if z >= 0.8:
        return "forward"    # W/S
    if x >= 0.8:
        return "lateral"    # A/D
    return "diagonal"       # z.B. W+D


def measure_pair(before: np.ndarray, after: np.ndarray, dt: float, camera: Camera, mask: np.ndarray) -> PairMotion | None:
    """Kameradrehung und Parallaxe-Rest zwischen zwei Szenen-Frames (oder None, wenn unsicher)."""
    if not 0 < dt <= MAX_PAIR_GAP:
        return None
    corners = cv2.goodFeaturesToTrack(before, maxCorners=160, qualityLevel=0.01, minDistance=6, mask=mask)
    if corners is None or len(corners) < MIN_TRACKS:
        return None
    lk = dict(winSize=(21, 21), maxLevel=4)
    target, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, corners, None, **lk)
    if target is None or ok is None:
        return None
    back, ok_back, _ = cv2.calcOpticalFlowPyrLK(after, before, target, None, **lk)
    if back is None or ok_back is None:
        return None
    reliable = (ok.ravel() == 1) & (ok_back.ravel() == 1) & (np.linalg.norm(back - corners, axis=2).ravel() < 1.0)
    # Schnitt, Blitz oder Rauch: Die meisten Punkte lassen sich nicht sauber zurückverfolgen
    if reliable.sum() < max(MIN_TRACKS, 0.35 * len(corners)):
        return None
    start = corners[reliable].reshape(-1, 2)
    end = target[reliable].reshape(-1, 2)
    w, h = camera.width, camera.height
    inside = (end[:, 0] >= 0) & (end[:, 0] < w) & (end[:, 1] >= 0) & (end[:, 1] < h)
    start, end = start[inside], end[inside]
    if len(start) < MIN_TRACKS:
        return None
    # Punkte müssen über das Bild verteilt sein, sonst sagt die Messung nichts über die Szene
    spread_x, spread_y = np.ptp(start, axis=0)
    if spread_x < 0.30 * w or spread_y < 0.15 * h:
        return None
    b_start, b_end = camera.bearings(start), camera.bearings(end)
    rotation, residuals = robust_rotation(b_start, b_end)
    translation = float(np.percentile(residuals, TRANSLATION_PERCENTILE))
    if translation / dt > 400:  # physikalisch unplausibel → Fehlzuordnung
        return None
    direction = translation_direction(start, end, camera) if translation / dt >= 4.0 else None
    return PairMotion(rotation_angle(rotation) / dt, translation / dt, len(start), direction)


def viewmodel_speed(before: np.ndarray, after: np.ndarray, dt: float) -> float | None:
    """Dominante Verschiebung im Waffenbereich (Waffenbereich-Breiten pro Sekunde)."""
    if not 0 < dt <= MAX_PAIR_GAP:
        return None
    window = cv2.createHanningWindow((before.shape[1], before.shape[0]), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(before.astype(np.float32), after.astype(np.float32), window)
    return float(np.hypot(dx, dy) / before.shape[1] / dt)


# --------------------------------------------------------------------------
# Auswertung pro Schuss
# --------------------------------------------------------------------------
@dataclass
class Sample:
    pts: float
    scene: np.ndarray
    weapon: np.ndarray | None = None
    ammo: np.ndarray | None = None
    thumb: np.ndarray | None = None  # kleines Farbbild für die Schussliste


def classify_movement(translation_dps: float | None, bob: float | None, thr: Thresholds) -> Movement:
    by_translation: Movement | None = None
    if translation_dps is not None:
        if translation_dps >= thr.moving_translation_dps:
            by_translation = "moving"
        elif translation_dps <= thr.still_translation_dps:
            by_translation = "still"
        else:
            by_translation = "unclear"
    by_bob: Movement | None = None
    if bob is not None and thr.moving_bob is not None:
        if bob >= thr.moving_bob:
            by_bob = "moving"
        elif thr.still_bob is not None and bob <= thr.still_bob:
            by_bob = "still"
        else:
            by_bob = "unclear"
    if "moving" in (by_translation, by_bob):
        return "moving"
    if by_translation == "still" and by_bob in (None, "still"):
        return "still"
    if by_translation is None and by_bob == "still":
        return "still"
    return "unclear"


def _mean_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(cv2.absdiff(a, b)))


def _spike_score(frames: list[np.ndarray], pre_count: int, floor: float) -> float | None:
    """Größte Änderung zwischen aufeinanderfolgenden Frames nach dem Schuss relativ zum Rauschen davor."""
    if pre_count < 2 or len(frames) - pre_count < 1:
        return None
    diffs = [_mean_diff(a, b) for a, b in zip(frames, frames[1:], strict=False)]
    baseline = float(np.median(diffs[: pre_count - 1])) if pre_count > 2 else diffs[0]
    after = max(diffs[pre_count - 1 :])
    return after / max(baseline, floor)


def _spaced(samples: list[Sample], spacing: float) -> list[Sample]:
    """Samples mit ungefähr gleichem Abstand, vom letzten aus rückwärts gewählt."""
    picked: list[Sample] = []
    for s in reversed(samples):
        if not picked or picked[-1].pts - s.pts >= spacing * 0.8:
            picked.append(s)
    return picked[::-1]


def evaluate_shot(t: float, samples: list[Sample], camera: Camera, mask: np.ndarray, thr: Thresholds) -> dict:
    event: dict = {
        "time": round(t, 3), "own": None, "own_score": None, "movement": "unclear",
        "rotation_dps": None, "translation_dps": None, "viewmodel": None, "flick": None,
    }
    pre = _spaced([s for s in samples if t - LOOKBACK <= s.pts <= t - GUARD], SAMPLE_INTERVAL)
    post = [s for s in samples if t - GUARD < s.pts <= t + LOOKAHEAD]

    # Eigener Schuss? Sprung im Waffen- oder Munitionsbereich direkt nach dem Geräusch
    if len(pre) >= 2 and post:
        window = pre[-3:] + post
        weapon = _spike_score([s.weapon for s in window], len(pre[-3:]), WEAPON_FLOOR)
        ammo = _spike_score([s.ammo for s in window], len(pre[-3:]), AMMO_FLOOR)
        scores = [x for x in (weapon, ammo) if x is not None]
        if scores:
            event["own_score"] = round(max(scores), 2)
            event["own"] = max(scores) >= thr.own_shot_score

    # Bewegung kurz vor dem Schuss (die letzten bis zu drei Frame-Paare)
    pairs = list(zip(pre, pre[1:], strict=False))[-3:]
    motions = [m for a, b in pairs if (m := measure_pair(a.scene, b.scene, b.pts - a.pts, camera, mask))]
    bobs = [v for a, b in pairs if (v := viewmodel_speed(a.weapon, b.weapon, b.pts - a.pts)) is not None]
    if len(motions) >= 2 or (motions and len(pairs) == 1):
        event["rotation_dps"] = round(float(np.median([m.rotation_dps for m in motions])), 1)
        event["translation_dps"] = round(float(np.median([m.translation_dps for m in motions])), 1)
        event["flick"] = event["rotation_dps"] >= thr.flick_dps
    if bobs:
        event["viewmodel"] = round(float(np.median(bobs)), 3)
    event["movement"] = classify_movement(event["translation_dps"], event["viewmodel"], thr)
    event["direction"] = None
    if event["movement"] == "moving":
        directions = [m.direction for m in motions if m.direction is not None]
        if directions:
            # Vorzeichen ist mehrdeutig → an der ersten Richtung ausrichten, dann mitteln
            ref = directions[0]
            mean = np.mean([d if np.dot(d, ref) >= 0 else -d for d in directions], axis=0)
            event["direction"] = direction_label(mean / max(np.linalg.norm(mean), 1e-9))
    return event


def _resized(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    height = max(8, int(round(width * h / max(1, w))))
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def _make_sample(pts: float, frame: np.ndarray, weapon_roi: ROI, ammo_roi: ROI, thumbs: bool = False) -> Sample:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return Sample(
        pts=pts,
        scene=cv2.resize(gray, SCENE_SIZE, interpolation=cv2.INTER_AREA),
        weapon=_resized(crop_roi(gray, weapon_roi), WEAPON_WIDTH),
        ammo=_resized(crop_roi(gray, ammo_roi), AMMO_WIDTH),
        thumb=cv2.resize(frame, SCENE_SIZE, interpolation=cv2.INTER_AREA) if thumbs else None,
    )


def walk_windows(
    info: VideoInfo,
    times: list[float],
    make_sample: Callable[[float, np.ndarray], Sample],
    on_window: Callable[[int, float, list[Sample]], None],
    before: float = LOOKBACK + SAMPLE_INTERVAL,
    after: float = LOOKAHEAD,
    progress: Callable[[float], None] | None = None,
) -> None:
    """Dekodiert das Video einmal von vorne nach hinten und ruft `on_window(index, t, samples)` auf,
    sobald das Zeitfenster [t - before, t + after] vollständig gelesen ist. Lücken ohne Ereignisse
    werden übersprungen (Suchen statt Dekodieren)."""
    order = sorted((t, i) for i, t in enumerate(times) if 0 < t <= info.duration)
    done: set[int] = set()
    if order:
        capture = cv2.VideoCapture(str(info.path), cv2.CAP_FFMPEG)
        samples: deque[Sample] = deque()
        j = 0
        previous_pts = last_sample = float("-inf")
        last_seek: float | None = None
        try:
            while j < len(order) and capture.grab():
                pts = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if not isfinite(pts) or pts <= previous_pts:
                    continue
                previous_pts = pts
                while j < len(order) and pts > order[j][0] + after:
                    t, index = order[j]
                    on_window(index, t, list(samples))
                    done.add(index)
                    j += 1
                    if progress and j % 25 == 0:
                        progress(j / len(order))
                if j >= len(order):
                    break
                earliest = order[j][0] - before
                if earliest - pts > SEEK_GAP and earliest != last_seek:
                    last_seek = earliest
                    if capture.set(cv2.CAP_PROP_POS_MSEC, (earliest - 0.5) * 1000):
                        samples.clear()
                        last_sample = float("-inf")
                    continue
                if pts < earliest or pts - last_sample < SAMPLE_INTERVAL * 0.8:
                    continue
                ok, frame = capture.retrieve()
                if not ok or frame is None:
                    continue
                samples.append(make_sample(pts, frame))
                last_sample = pts
                while samples and samples[0].pts < earliest:
                    samples.popleft()
        finally:
            capture.release()
        for t, index in order[j:]:
            on_window(index, t, list(samples))
            done.add(index)
    for index, t in enumerate(times):
        if index not in done:
            on_window(index, t, [])
    if progress:
        progress(1.0)


def analyze_shots(
    info: VideoInfo,
    times: list[float],
    *,
    weapon_roi: ROI,
    ammo_roi: ROI,
    minimap_roi: ROI,
    killfeed_roi: ROI,
    hfov_deg: float = 103.0,
    thresholds: Thresholds | None = None,
    thumbnail_dir: Path | None = None,
    max_thumbnails: int = 400,
    progress: Callable[[float], None] | None = None,
) -> list[dict]:
    """Wertet jeden Zeitpunkt in `times` aus. Reihenfolge der Ergebnisse = Reihenfolge der Eingabe.

    Mit `thumbnail_dir` wird für jeden eigenen Schuss ein kleines Bild kurz vor dem Schuss gespeichert.
    """
    thr = thresholds or Thresholds()
    camera = Camera(*SCENE_SIZE, hfov_deg)
    mask = scene_mask([minimap_roi, killfeed_roi, weapon_roi, ammo_roi])
    results: list[dict | None] = [None] * len(times)
    thumbs = {"count": 0}
    if thumbnail_dir is not None:
        thumbnail_dir.mkdir(parents=True, exist_ok=True)

    def on_window(index: int, t: float, samples: list[Sample]) -> None:
        event = evaluate_shot(t, samples, camera, mask, thr)
        if thumbnail_dir is not None and event["own"] and thumbs["count"] < max_thumbnails:
            before = [s for s in samples if s.pts <= t - GUARD and s.thumb is not None]
            if before:
                name = f"s{index:04d}.jpg"
                cv2.imwrite(str(thumbnail_dir / name), before[-1].thumb, [cv2.IMWRITE_JPEG_QUALITY, 72])
                event["thumb"] = name
                thumbs["count"] += 1
        results[index] = event

    walk_windows(
        info, times,
        lambda pts, frame: _make_sample(pts, frame, weapon_roi, ammo_roi, thumbs=thumbnail_dir is not None),
        on_window, progress=progress,
    )
    return [r for r in results if r is not None]
