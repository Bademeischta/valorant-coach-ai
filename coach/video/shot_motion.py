"""Dominante Bildbewegung vor Audioimpulsen aus einer POV-Aufnahme schätzen."""

from __future__ import annotations

from collections import deque
from math import isfinite
from typing import Literal, TypedDict

import cv2
import numpy as np

from coach.video.probe import VideoInfo

_WIDTH, _HEIGHT = 320, 180
_LOOKBACK = 0.20
_GUARD = 0.025
_SAMPLE_INTERVAL = 1 / 30
_MAX_PAIR_GAP = 0.085
_MIN_TRACKS = 12
# Bildbreiten pro Sekunde. Die Werte sind Heuristiken für Bildbewegung.
_LOW_SPEED = 0.06
_HIGH_SPEED = 0.18


class ShotMotion(TypedDict):
    time: float
    state: Literal["high", "low", "unknown"]
    motion: float | None


def _scene_mask() -> np.ndarray:
    mask = np.zeros((_HEIGHT, _WIDTH), dtype=np.uint8)
    mask[40:120, 21:299] = 255
    # Normale HUD-Positionen: Minimap, Killfeed, Fadenkreuz und Waffenmodell.
    mask[:79, :84] = 0
    mask[:63, 225:] = 0
    mask[69:109, 136:184] = 0
    mask[96:, :102] = 0
    mask[96:, 207:] = 0
    return mask


_MASK = _scene_mask()


def _movement(before: np.ndarray, after: np.ndarray, elapsed: float) -> float | None:
    if not 0 < elapsed <= _MAX_PAIR_GAP:
        return None
    start = cv2.goodFeaturesToTrack(before, maxCorners=90, qualityLevel=0.015, minDistance=6, mask=_MASK)
    if start is None or len(start) < _MIN_TRACKS:
        return None
    target, tracked, _ = cv2.calcOpticalFlowPyrLK(before, after, start, None)
    if target is None or tracked is None:
        return None
    start = start[tracked.ravel() == 1]
    target = target[tracked.ravel() == 1]
    if len(start) < _MIN_TRACKS:
        return None
    back, returned, _ = cv2.calcOpticalFlowPyrLK(after, before, target, None)
    if back is None or returned is None:
        return None
    reliable = (returned.ravel() == 1) & (np.linalg.norm(back - start, axis=2).ravel() < 1.25)
    start = start[reliable].reshape(-1, 2)
    target = target[reliable].reshape(-1, 2)
    coordinates = np.clip(np.rint(target).astype(int), (0, 0), (_WIDTH - 1, _HEIGHT - 1))
    in_scene = _MASK[coordinates[:, 1], coordinates[:, 0]] != 0
    start, target = start[in_scene], target[in_scene]
    if len(start) < _MIN_TRACKS:
        return None

    transform, inliers = cv2.estimateAffinePartial2D(
        start, target, method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=200,
    )
    if transform is None:
        return None
    accepted = inliers.ravel() == 1
    matched = start[accepted]
    if len(matched) < _MIN_TRACKS or accepted.mean() < 0.65:
        return None
    # Bewegung von kleinen, lokalen Objekten zählt nicht als Bewegung der ganzen Szene.
    spread_x, spread_y = np.ptp(matched, axis=0)
    if spread_x < 0.35 * _WIDTH or spread_y < 0.18 * _HEIGHT:
        return None
    scale = np.linalg.norm(transform[:, 0])
    if not 0.92 <= scale <= 1.08:
        return None

    displacement = np.linalg.norm(target[accepted] - matched, axis=1)
    median = float(np.median(displacement))
    if median > 0.10 * _WIDTH:
        return None
    # Bei einem Schnitt oder Blitz kann trotz einzelner übereinstimmender Kanten der
    # Großteil des transformierten Bildausschnitts nicht zur Folgeszene passen.
    warped = cv2.warpAffine(before, transform, (_WIDTH, _HEIGHT))
    warped_mask = cv2.warpAffine(_MASK, transform, (_WIDTH, _HEIGHT))
    overlap = (warped_mask == 255) & (_MASK == 255)
    if not overlap.any() or np.mean(cv2.absdiff(warped, after)[overlap] > 45) > 0.35:
        return None
    return median / (_WIDTH * elapsed)


def _estimate(time: float, samples: deque[tuple[float, np.ndarray]]) -> ShotMotion:
    result: ShotMotion = {"time": time, "state": "unknown", "motion": None}
    preceding = [(pts, frame) for pts, frame in samples if time - _LOOKBACK <= pts <= time - _GUARD]
    if len(preceding) < 3 or time - preceding[-1][0] > _GUARD + _MAX_PAIR_GAP:
        return result
    (first_t, first), (middle_t, middle), (last_t, last) = preceding[-3:]
    first_speed = _movement(first, middle, middle_t - first_t)
    last_speed = _movement(middle, last, last_t - middle_t)
    if first_speed is None or last_speed is None:
        return result
    result["motion"] = round((first_speed + last_speed) / 2, 4)
    if min(first_speed, last_speed) >= _HIGH_SPEED:
        result["state"] = "high"
    elif max(first_speed, last_speed) <= _LOW_SPEED:
        result["state"] = "low"
    return result


def measure_shot_motion(info: VideoInfo, onset_times: list[float]) -> list[ShotMotion]:
    """Misst Bildverschiebung vor Impulsen. Leitet daraus keine Tastenbewegung ab."""
    results: list[ShotMotion] = [{"time": time, "state": "unknown", "motion": None} for time in onset_times]
    pending = deque(sorted(
        (time, index) for index, time in enumerate(onset_times) if 0 < time <= info.duration
    ))
    if not pending:
        return results

    capture = cv2.VideoCapture(str(info.path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    samples: deque[tuple[float, np.ndarray]] = deque()
    previous_pts = float("-inf")
    last_sample = float("-inf")
    last_seek = None
    try:
        while pending and capture.grab():
            pts = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not isfinite(pts) or pts <= previous_pts:
                continue
            previous_pts = pts
            while pending and pts > pending[0][0] - _GUARD:
                time, index = pending.popleft()
                results[index] = _estimate(time, samples)
            if not pending:
                break

            earliest = pending[0][0] - _LOOKBACK
            if earliest - pts > 8 and earliest != last_seek:
                # Spärlich verteilte Ereignisse gebündelt ab dem nächsten Zeitfenster dekodieren.
                last_seek = earliest
                if capture.set(cv2.CAP_PROP_POS_MSEC, (earliest - 0.5) * 1000):
                    samples.clear()
                    last_sample = float("-inf")
            if pts < earliest or pts - last_sample < _SAMPLE_INTERVAL - 0.001:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                continue
            scaled = cv2.resize(frame, (_WIDTH, _HEIGHT), interpolation=cv2.INTER_AREA)
            samples.append((pts, cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)))
            last_sample = pts
            while samples[0][0] < pts - _LOOKBACK:
                samples.popleft()
    finally:
        capture.release()

    for time, index in pending:
        results[index] = _estimate(time, samples)
    return results
