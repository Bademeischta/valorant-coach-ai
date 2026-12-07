"""Bildgeometrie der Aufnahme: Spielbild ohne schwarze Balken, Seitenverhältnis, Sichtfeld.

Valorant wird nicht nur in 16:9 gespielt (z.B. 1920×1324). Damit die Bewegungsmessung
stimmt, muss das Bild unverzerrt bleiben und das Sichtfeld passen – sonst sieht eine
reine Mausdrehung wie Laufen aus.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from coach.config import ROI
from coach.video.frames import extract_frames
from coach.video.probe import VideoInfo

SCENE_WIDTH = 320
REFERENCE_ASPECT = 16 / 9
BAR_LEVEL = 14            # Helligkeit, bis zu der eine Zeile/Spalte als schwarzer Balken gilt
MIN_BAR = 0.01            # kleinere Ränder ignorieren


@dataclass(frozen=True)
class FrameGeometry:
    width: int
    height: int
    content: tuple[int, int, int, int]  # x0, y0, x1, y1 in Pixeln (Spielbild ohne Balken)

    @classmethod
    def full(cls, width: int, height: int) -> "FrameGeometry":
        return cls(width, height, (0, 0, width, height))

    @property
    def content_size(self) -> tuple[int, int]:
        x0, y0, x1, y1 = self.content
        return x1 - x0, y1 - y0

    @property
    def aspect(self) -> float:
        w, h = self.content_size
        return w / max(h, 1)

    @property
    def scene_size(self) -> tuple[int, int]:
        """Arbeitsgröße für die Bewegungsmessung – gleiches Seitenverhältnis wie das Spielbild."""
        h = int(round(SCENE_WIDTH / self.aspect / 2)) * 2
        return SCENE_WIDTH, max(90, h)

    @property
    def letterboxed(self) -> bool:
        return self.content != (0, 0, self.width, self.height)

    def crop(self, frame: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = self.content
        return frame[y0:y1, x0:x1]

    def to_dict(self) -> dict:
        return {
            "width": self.width, "height": self.height, "content": list(self.content),
            "aspect": round(self.aspect, 3), "letterboxed": self.letterboxed,
        }


def detect_content(info: VideoInfo, samples: int = 10) -> FrameGeometry:
    """Erkennt schwarze Balken (Letterbox/Pillarbox), die in allen Stichproben schwarz sind."""
    if info.duration <= 0 or not info.width:
        return FrameGeometry.full(info.width, info.height)
    times = list(np.linspace(info.duration * 0.1, info.duration * 0.9, samples))
    try:
        frames = extract_frames(info.path, times)
    except Exception:  # noqa: BLE001 – ohne Stichproben einfach das ganze Bild nehmen
        return FrameGeometry.full(info.width, info.height)
    bright = np.max([f.max(axis=2) for f in frames], axis=0)  # hellster Wert über alle Stichproben
    rows = np.nonzero(bright.max(axis=1) > BAR_LEVEL)[0]
    cols = np.nonzero(bright.max(axis=0) > BAR_LEVEL)[0]
    if len(rows) == 0 or len(cols) == 0:
        return FrameGeometry.full(info.width, info.height)
    y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    if y0 < MIN_BAR * info.height and info.height - y1 < MIN_BAR * info.height:
        y0, y1 = 0, info.height
    if x0 < MIN_BAR * info.width and info.width - x1 < MIN_BAR * info.width:
        x0, x1 = 0, info.width
    return FrameGeometry(info.width, info.height, (x0, y0, x1, y1))


def adapt_roi(roi: ROI, aspect: float, reference: float = REFERENCE_ASPECT) -> ROI:
    """Rechnet einen für `reference` (16:9) definierten HUD-Bereich auf ein anderes Seitenverhältnis um.

    Valorant (Unreal Engine) skaliert das HUD mit der kürzeren Bildseite und verankert es an
    Rändern und Mitte. Vertikal bleiben die Anteile gleich, horizontal werden die Elemente bei
    schmaleren Bildern relativ breiter.
    """
    if reference <= 0 or abs(aspect - reference) < 0.01:
        return roi
    k = reference / aspect
    x0, y0, x1, y1 = roi
    if x1 <= 0.5:                      # links verankert
        nx0, nx1 = x0 * k, x1 * k
    elif x0 >= 0.5:                    # rechts verankert
        nx0, nx1 = 1 - (1 - x0) * k, 1 - (1 - x1) * k
    else:                              # mittig
        nx0, nx1 = 0.5 + (x0 - 0.5) * k, 0.5 + (x1 - 0.5) * k
    nx0, nx1 = max(0.0, min(nx0, nx1)), min(1.0, max(nx0, nx1))
    return (nx0, y0, nx1, y1)


def valorant_hfov(aspect: float, hfov_16_9: float = 103.0) -> float:
    """Horizontales Sichtfeld, das Valorant bei diesem Seitenverhältnis rendert.

    Valorant hält das vertikale Sichtfeld fest (103° horizontal bei 16:9 ≈ 70,5° vertikal). Schmalere
    Formate wie 1920×1324 oder 4:3 zeigen daher seitlich weniger: 1920×1324 ≈ 91,3°.
    """
    half = np.tan(np.radians(hfov_16_9) / 2) / REFERENCE_ASPECT * aspect
    return float(np.degrees(2 * np.arctan(half)))


def roi_pixels(roi: ROI, size: tuple[int, int]) -> tuple[int, int, int, int]:
    w, h = size
    x0, y0, x1, y1 = roi
    return int(x0 * w), int(y0 * h), max(int(x0 * w) + 1, int(np.ceil(x1 * w))), max(int(y0 * h) + 1, int(np.ceil(y1 * h)))


def crop_roi(img: np.ndarray, roi: ROI) -> np.ndarray:
    x0, y0, x1, y1 = roi_pixels(roi, (img.shape[1], img.shape[0]))
    return img[y0:y1, x0:x1]


# --------------------------------------------------------------------------
# Sichtfeld aus Kameradrehungen schätzen
# --------------------------------------------------------------------------
def _bearings(points: np.ndarray, size: tuple[int, int], hfov: float) -> np.ndarray:
    w, h = size
    f = (w / 2) / np.tan(np.radians(hfov) / 2)
    rays = np.column_stack([(points[:, 0] - (w - 1) / 2) / f, (points[:, 1] - (h - 1) / 2) / f, np.ones(len(points))])
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def _rotation_residual(start: np.ndarray, end: np.ndarray, size: tuple[int, int], hfov: float) -> float:
    """Median-Restfehler einer robust angepassten Drehung (ruhende HUD-Reste, Gegner fallen raus)."""
    a, b = _bearings(start, size, hfov), _bearings(end, size, hfov)
    keep = np.arange(len(a))
    for _ in range(3):
        u, _, vt = np.linalg.svd(a[keep].T @ b[keep])
        d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
        r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
        res = np.degrees(np.arccos(np.clip(np.sum((a @ r.T) * b, axis=1), -1, 1)))
        keep = np.argsort(res)[: max(8, int(0.6 * len(res)))]
    return float(np.median(res))


def estimate_hfov(
    pairs: list[tuple[np.ndarray, np.ndarray]],
    size: tuple[int, int],
    low: float = 60.0,
    high: float = 130.0,
) -> float | None:
    """Sichtfeld, bei dem Kameradrehungen am besten als reine Drehung erklärbar sind.

    Bei falschem Sichtfeld passen Bildmitte und Bildrand nicht zur selben Drehung. Nur Paare
    mit deutlicher Drehung zählen; Paare mit Laufbewegung (Parallaxe) werden im zweiten
    Durchgang aussortiert. None, wenn die Daten kein eindeutiges Minimum liefern.
    """
    usable = [(a, b) for a, b in pairs if len(a) >= 20 and np.median(np.linalg.norm(b - a, axis=1)) >= 2.0]
    if len(usable) < 6:
        return None
    grid = np.arange(low, high + 0.1, 2.0)

    def score(subset: list, fovs: np.ndarray) -> np.ndarray:
        return np.array([np.median([_rotation_residual(a, b, size, f) for a, b in subset]) for f in fovs])

    first = grid[int(np.argmin(score(usable, grid)))]
    residuals = np.array([_rotation_residual(a, b, size, first) for a, b in usable])
    clean = [p for p, r in zip(usable, residuals, strict=True) if r <= np.median(residuals)]
    fine = np.arange(max(low, first - 3), min(high, first + 3) + 0.01, 0.5)
    scores = score(clean, fine)
    best = float(fine[int(np.argmin(scores))])
    # Eindeutig? Am Rand des Suchbereichs oder flache Kurve → nicht vertrauen
    edge = score(clean, np.array([low, high]))
    if best <= low + 1 or best >= high - 1 or scores.min() >= 0.8 * edge.min():
        return None
    return best
