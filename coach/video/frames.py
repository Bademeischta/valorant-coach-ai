"""Frame-Extraktion, Zuschnitte (Minimap) und Kontaktbögen für die KI."""

from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from math import floor
from pathlib import Path

import cv2
import numpy as np

from coach.config import ROI
from coach.video.hud import crop_roi
from coach.video.probe import VideoError, VideoInfo


def last_sample_time(info: VideoInfo) -> float:
    # Die Videodauer enthält das Anzeigeintervall des letzten Frames.
    # Runde auf die Suchgenauigkeit ab, damit ffmpeg nicht dahinter springt.
    return max(0.0, floor((info.duration - max(0.001, 1 / info.fps)) * 1000) / 1000)


def fmt_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    m, s = divmod(seconds, 60)
    h, m = divmod(int(m), 60)
    if h:
        return f"{h}:{m:02d}:{s:04.1f}"
    return f"{m}:{s:04.1f}"


def extract_frame(path: str | Path, t: float) -> np.ndarray:
    """Liest das Bild zum Zeitpunkt `t` in voller Auflösung (BGR)."""
    cmd = [
        "ffmpeg", "-v", "error", "-ss", f"{max(0.0, t):.3f}", "-i", str(path),
        "-frames:v", "1", "-an", "-c:v", "bmp", "-f", "image2pipe", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        raise VideoError(f"Frame bei {t:.2f}s konnte nicht gelesen werden.")
    img = cv2.imdecode(np.frombuffer(proc.stdout, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise VideoError(f"Frame bei {t:.2f}s konnte nicht dekodiert werden.")
    return img


def extract_frames(path: str | Path, times: list[float], workers: int = 4) -> list[np.ndarray]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda t: extract_frame(path, t), times))


def resize_width(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= width:
        return img
    height = int(round(h * width / w))
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def encode_jpeg(img: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise VideoError("JPEG-Kodierung fehlgeschlagen.")
    return buf.tobytes()


def stamp(img: np.ndarray, text: str, scale: float = 0.6) -> np.ndarray:
    """Schreibt einen Zeitstempel unten links ins Bild (gut lesbar mit Hintergrund)."""
    out = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
    h = out.shape[0]
    pad = 4
    cv2.rectangle(out, (0, h - th - base - 2 * pad), (tw + 2 * pad, h), (0, 0, 0), -1)
    cv2.putText(out, text, (pad, h - base - pad), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return out


def minimap_crop(img: np.ndarray, roi: ROI, size: int = 512) -> np.ndarray:
    crop = crop_roi(img, roi)
    h, w = crop.shape[:2]
    scale = size / max(h, w)
    return cv2.resize(crop, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)


def contact_sheet(
    tiles: list[np.ndarray],
    labels: list[str],
    cols: int = 4,
    tile_width: int = 384,
) -> np.ndarray:
    """Setzt mehrere Bilder in ein Raster (spart Tokens beim Match-Überblick)."""
    if not tiles:
        raise ValueError("Keine Bilder für den Kontaktbogen.")
    resized = [stamp(resize_width(t, tile_width), lbl, scale=0.5) for t, lbl in zip(tiles, labels, strict=True)]
    th = max(t.shape[0] for t in resized)
    tw = tile_width
    rows = (len(resized) + cols - 1) // cols
    sheet = np.zeros((rows * th + (rows - 1) * 4, cols * tw + (cols - 1) * 4, 3), dtype=np.uint8)
    for i, tile in enumerate(resized):
        r, c = divmod(i, cols)
        y, x = r * (th + 4), c * (tw + 4)
        sheet[y : y + tile.shape[0], x : x + tile.shape[1]] = tile
    return sheet


def evenly_spaced(start: float, end: float, n: int) -> list[float]:
    if n <= 1 or end <= start:
        return [round((start + end) / 2, 3)]
    step = (end - start) / (n - 1)
    return [round(start + i * step, 3) for i in range(n)]
