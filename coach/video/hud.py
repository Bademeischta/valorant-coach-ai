"""HUD-basierte Signale.

Der Killfeed (oben rechts) ändert sich genau dann, wenn jemand stirbt. Wir lesen
ihn mit wenigen Bildern pro Sekunde in kleiner Auflösung, vergleichen die
Veränderung mit einer Referenzregion daneben (Kamerabewegung, Szenenwechsel)
und finden so Kill-Ereignisse – ohne OCR und ohne die Szene zu verstehen.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from coach.config import ROI


@dataclass
class KillfeedEvent:
    time: float
    strength: float


def crop_roi(img: np.ndarray, roi: ROI) -> np.ndarray:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = roi
    return img[int(y0 * h) : max(int(y1 * h), int(y0 * h) + 1), int(x0 * w) : max(int(x1 * w), int(x0 * w) + 1)]


def _union(a: ROI, b: ROI) -> ROI:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _relative(roi: ROI, box: ROI) -> ROI:
    bw, bh = box[2] - box[0], box[3] - box[1]
    return (
        (roi[0] - box[0]) / bw,
        (roi[1] - box[1]) / bh,
        (roi[2] - box[0]) / bw,
        (roi[3] - box[1]) / bh,
    )


def read_region_frames(
    path: str | Path,
    box: ROI,
    fps: float,
    out_width: int = 320,
    src_width: int = 1920,
    src_height: int = 1080,
):
    """Generator: (Zeit, Graustufenbild) der Region `box` mit `fps` Bildern/s."""
    x0, y0, x1, y1 = box
    crop_w = max(2, int((x1 - x0) * src_width))
    crop_h = max(2, int((y1 - y0) * src_height))
    out_h = max(2, int(round(out_width * crop_h / crop_w / 2)) * 2)
    vf = (
        f"fps={fps},"
        f"crop=iw*{x1 - x0:.4f}:ih*{y1 - y0:.4f}:iw*{x0:.4f}:ih*{y0:.4f},"
        f"scale={out_width}:{out_h},format=gray"
    )
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-an", "-vf", vf, "-f", "rawvideo", "-"]
    frame_bytes = out_width * out_h
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None
    i = 0
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield i / fps, np.frombuffer(buf, dtype=np.uint8).reshape(out_h, out_width)
            i += 1
    finally:
        proc.stdout.close()
        proc.wait()


def _band_diff(cur: np.ndarray, prev: np.ndarray, band_frac: float = 0.14) -> float:
    """Stärkste Veränderung in einem horizontalen Streifen (Killfeed-Einträge sind Zeilen)."""
    rows = np.mean(np.abs(cur - prev), axis=1)
    k = max(1, int(round(rows.size * band_frac)))
    if rows.size <= k:
        return float(np.mean(rows))
    return float(np.max(np.convolve(rows, np.ones(k) / k, mode="valid")))


def killfeed_activity(
    path: str | Path,
    killfeed_roi: ROI,
    ref_roi: ROI,
    fps: float = 4.0,
    src_size: tuple[int, int] = (1920, 1080),
    duration: float | None = None,
    on_progress: Callable[[float], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Liefert (Zeiten, Aktivität, Kanten-Inhalt) für die Killfeed-Region."""
    box = _union(killfeed_roi, ref_roi)
    kf_rel = _relative(killfeed_roi, box)
    ref_rel = _relative(ref_roi, box)
    times: list[float] = []
    activity: list[float] = []
    content: list[float] = []
    prev_kf = prev_ref = None
    for t, img in read_region_frames(path, box, fps, src_width=src_size[0], src_height=src_size[1]):
        kf = crop_roi(img, kf_rel).astype(np.float32)
        ref = crop_roi(img, ref_rel).astype(np.float32)
        edges = float(np.mean(np.abs(cv2.Laplacian(kf, cv2.CV_32F))))
        if prev_kf is None:
            act = 0.0
        else:
            d_kf = _band_diff(kf, prev_kf)
            d_ref = _band_diff(ref, prev_ref)
            act = max(0.0, d_kf - 0.8 * d_ref)
        times.append(t)
        activity.append(act)
        content.append(edges)
        prev_kf, prev_ref = kf, ref
        if on_progress and duration and len(times) % 40 == 0:
            on_progress(min(1.0, t / duration))
    return np.array(times), np.array(activity), np.array(content)


def detect_killfeed_events(
    times: np.ndarray,
    activity: np.ndarray,
    content: np.ndarray,
    fps: float = 4.0,
    min_separation: float = 0.75,
) -> list[KillfeedEvent]:
    """Findet Zeitpunkte, an denen ein neuer Killfeed-Eintrag erscheint."""
    if activity.size < 4:
        return []
    med = float(np.median(activity))
    mad = float(np.median(np.abs(activity - med))) + 1e-6
    threshold = max(med + 6.0 * mad, 4.0)
    look = max(1, int(round(fps)))  # ~1 s
    events: list[KillfeedEvent] = []
    for i in range(1, activity.size - 1):
        a = activity[i]
        if a < threshold or a < activity[i - 1] or a < activity[i + 1]:
            continue
        # Nur Erscheinen zählen (Inhalt nimmt zu), nicht das Ausblenden alter Einträge
        before = float(np.mean(content[max(0, i - look) : i]))
        after = float(np.mean(content[i : min(content.size, i + look)]))
        if after <= before * 1.02:
            continue
        t = float(times[i])
        if events and t - events[-1].time < min_separation:
            if a / threshold > events[-1].strength:
                events[-1] = KillfeedEvent(t, a / threshold)
            continue
        events.append(KillfeedEvent(t, float(a / threshold)))
    return events


def find_killfeed_events(
    path: str | Path,
    killfeed_roi: ROI,
    ref_roi: ROI,
    fps: float = 4.0,
    src_size: tuple[int, int] = (1920, 1080),
    duration: float | None = None,
    on_progress: Callable[[float], None] | None = None,
) -> list[KillfeedEvent]:
    times, activity, content = killfeed_activity(
        path, killfeed_roi, ref_roi, fps, src_size, duration=duration, on_progress=on_progress
    )
    return detect_killfeed_events(times, activity, content, fps)
