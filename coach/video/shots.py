"""Schussanalyse für fertige POV-Aufnahmen.

Für jeden akustischen Schusskandidaten:

* **Eigener Schuss?** Nur wenn die Munition im Magazin direkt danach sinkt (Ziffernleser,
  siehe ammo.py). Nachladen (Munition steigt) und Waffenwechsel zählen nicht. Ist die Anzeige
  unlesbar, bleibt der Schuss unbestätigt.
* **Bewegung kurz vor dem Schuss:** gemessen am letzten Bildpaar unmittelbar vor dem Schuss,
  nicht an älteren Frames – ein Stopp 50–70 ms vorher zählt als Stillstand. Getrackte
  Bildpunkte werden über das Sichtfeld in Blickrichtungen umgerechnet; eine reine
  Kameradrehung (Maus) erklärt alle Punkte, was übrig bleibt (Parallaxe, Expansion), ist
  Körperbewegung. Zusätzlich wird das Wippen der Waffe gemessen.

Das Bild wird dabei nie verzerrt: schwarze Balken werden abgeschnitten, das Seitenverhältnis
bleibt erhalten (auch bei z.B. 1920×1324), das Sichtfeld wird aus Drehungen geschätzt.
"""

from __future__ import annotations

import bisect
import json
from collections import deque
from dataclasses import asdict, dataclass, field, fields, replace
from math import isfinite
from pathlib import Path
from typing import Callable, Literal

import cv2
import numpy as np

from coach.config import ROI
from coach.video.ammo import SYNC_TOLERANCE, AmmoStep, ammo_steps, confirm_shots, estimate_sync, read_magazine
from coach.video.geometry import FrameGeometry, crop_roi
from coach.video.probe import VideoInfo

WEAPON_WIDTH = 160
AMMO_MAX_HEIGHT = 120   # Munitionsausschnitt für den Ziffernleser höchstens so hoch (Tempo)

PRE_WINDOW = 0.22       # s vor dem Schuss: alter Munitionsstand und Bewegung
GUARD = 0.02            # Frames direkt am Schuss nicht für Bewegung nutzen (Rückstoß)
POST_WINDOW = 0.30      # s nach dem Schuss: neuer Munitionsstand
SAMPLE_INTERVAL = 1 / 60
PAIR_SPACING = 1 / 30   # größter übliche Abstand eines Messpaars (30-fps-Aufnahmen)
MIN_PAIR_GAP = 0.012
MAX_PAIR_GAP = 0.085
LATEST_PAIR_END = 0.09  # das Messpaar muss so kurz vor dem Schuss enden, sonst "unklar"
SEEK_GAP = 8.0
MIN_TRACKS = 12
STATIC_CHECK_PX = 1.5                 # ab dieser erwarteten Bildbewegung durch Drehung …
STATIC_SHARE = 0.3                    # … gelten Punkte mit weniger als 30 % davon als Overlay
BOB_MAX_ROTATION = 60.0               # °/s Kameradrehung, ab der das Waffen-Wippen nicht zählt
BURST_GAP = 0.22                      # s: kürzerer Abstand zum vorigen eigenen Schuss = Folgeschuss derselben Salve
RECOIL_SETTLE = 0.4                   # s: so lange wackelt die Waffe nach einem Schuss (Wippen kein Laufsignal)
RECOIL_MARGIN_DPS = 3.0               # Mindestaufschlag auf die Bewegt-Schwelle bei Folgeschüssen
DIRECTION_PAIRS = 5                   # Bildpaare, über die die Laufrichtung gemittelt wird
DIAGONAL_BAND = (27.0, 63.0)          # Grad zwischen vorwärts (0°) und seitlich (90°)
MIN_CORNER_STRENGTH = 3e-4             # kleinster Eigenwert eines brauchbaren Verfolgungspunkts
EDGE_KERNEL = np.ones((13, 13), np.uint8)  # Punkte ≥ 6 px vom Maskenrand entfernt
WEAPON_FLOOR = 1.5
AMMO_FLOOR = 1.0

# Feste Ausschlüsse (relativ zum Spielbild): Fadenkreuz, untere HUD-Leiste
CROSSHAIR_ROI: ROI = (0.44, 0.40, 0.56, 0.60)
BOTTOM_HUD_ROI: ROI = (0.0, 0.86, 1.0, 1.0)

Movement = Literal["moving", "still", "unclear"]
Direction = Literal["lateral", "forward", "vertical", "diagonal"]
CALIBRATION_VERSION = 2
ASPECT_TOLERANCE = 0.03   # Abweichung im Seitenverhältnis, ab der eine Kalibrierung nicht mehr passt


# --------------------------------------------------------------------------
# Schwellen und Kalibrierungsstatus
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Thresholds:
    # Parallaxe-Rest nach Abzug der Drehung, in Grad pro Sekunde
    moving_translation_dps: float = 12.0
    still_translation_dps: float = 6.0
    # Wippen des Waffenmodells in Waffenbereich-Breiten pro Sekunde (nur nach Kalibrierung)
    moving_bob: float | None = None
    still_bob: float | None = None
    # Nur für den Notfall-Modus ohne Munitionsanzeige: Sprung im Waffenbereich
    own_shot_score: float = 2.0
    # Kameradrehung, ab der ein Schuss als "nach einem Flick" gilt
    flick_dps: float = 150.0
    # Anteil der Kameradrehung, der als scheinbare Parallaxe durchschlägt (kleine Sichtfeld- und
    # Verfolgungsfehler wachsen mit der Drehgeschwindigkeit). Wird bei der Kalibrierung bestimmt.
    rotation_leak: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Thresholds":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass(frozen=True)
class CalibrationState:
    thresholds: Thresholds = field(default_factory=Thresholds)
    calibrated: bool = False      # Kalibrierung vorhanden und Qualitätsprüfung bestanden
    validated: bool = False       # zusätzlich an separaten Aufnahmen bestanden → Coaching-Urteile
    hfov_deg: float | None = None  # aus den Range-Clips geschätztes Sichtfeld
    reason: str | None = None     # warum nicht aktiv
    aspect: float | None = None   # Seitenverhältnis der Range-Clips

    def to_dict(self) -> dict:
        return {"calibrated": self.calibrated, "validated": self.validated, "reason": self.reason,
                "hfov_deg": self.hfov_deg, "aspect": self.aspect}

    def for_aspect(self, aspect: float) -> "CalibrationState":
        """Kalibrierung gilt nur für Videos im selben Seitenverhältnis (HUD-Größe, Sichtfeld, Parallaxe)."""
        if not self.calibrated or self.aspect is None or abs(aspect - self.aspect) <= ASPECT_TOLERANCE:
            return self
        return CalibrationState(reason=(
            f"Die Kalibrierung wurde im Format {self.aspect:.2f}:1 aufgenommen, dieses Video ist "
            f"{aspect:.2f}:1. Bitte im aktuellen Format neu kalibrieren und prüfen."))


def load_calibration(path: Path) -> CalibrationState:
    """Liest data/calibration.json. Aktiv ist sie nur, wenn sie aktuell ist und bestanden hat."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return CalibrationState(reason="Noch nicht kalibriert.")
    try:
        thresholds = Thresholds.from_dict(data["thresholds"])
    except (KeyError, TypeError):
        return CalibrationState(reason="Kalibrierungsdatei ist beschädigt.")
    if data.get("version") != CALIBRATION_VERSION:
        return CalibrationState(reason="Kalibrierung stammt aus einer älteren Version – bitte neu kalibrieren.")
    if not data.get("passed"):
        reasons = "; ".join(data.get("failures") or []) or "Qualitätsprüfung nicht bestanden"
        return CalibrationState(reason=f"Kalibrierung nicht bestanden: {reasons}")
    validation = data.get("validation") or {}
    validated = bool(validation.get("passed"))
    reason = None if validated else (
        "Noch nicht an separaten Aufnahmen geprüft." if not validation
        else "Prüfung an separaten Aufnahmen nicht bestanden: " + "; ".join(validation.get("failures") or [])
    )
    return CalibrationState(thresholds, True, validated, data.get("hfov_deg"), reason, data.get("aspect"))


def load_thresholds(path: Path) -> tuple[Thresholds, bool]:
    """(Schwellen, aktiv?) – inaktive oder fehlende Kalibrierung liefert Standardwerte."""
    state = load_calibration(path)
    return (state.thresholds if state.calibrated else Thresholds()), state.calibrated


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

    def project(self, rays: np.ndarray) -> np.ndarray:
        cx, cy = (self.width - 1) / 2, (self.height - 1) / 2
        z = np.maximum(rays[:, 2], 1e-6)
        return np.column_stack([rays[:, 0] / z * self.focal + cx, rays[:, 1] / z * self.focal + cy])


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


def scene_mask(rois: list[ROI], size: tuple[int, int], static: np.ndarray | None = None) -> np.ndarray:
    """Bereich der Spielwelt ohne HUD, Fadenkreuz, Waffenmodell und statische Einblendungen."""
    w, h = size
    mask = np.zeros((h, w), dtype=np.uint8)
    # Der Boden unten im Bild ist meist die nächste Geometrie und zeigt die stärkste Parallaxe
    mask[int(0.12 * h) : int(0.86 * h), int(0.04 * w) : int(0.96 * w)] = 255
    for x0, y0, x1, y1 in [*rois, CROSSHAIR_ROI, BOTTOM_HUD_ROI]:
        mask[int(y0 * h) : int(np.ceil(y1 * h)), int(x0 * w) : int(np.ceil(x1 * w))] = 0
    if static is not None and static.shape == mask.shape:
        mask[static] = 0
    return mask


def track_points(before: np.ndarray, after: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Zuverlässig vor- und zurückverfolgte Bildpunkte (oder None bei Schnitt/Blitz/Rauch)."""
    # Abstand zum Maskenrand: Sonst reicht das Verfolgungsfenster in HUD/Waffe hinein, und der
    # Punkt "klebt" während einer Mausdrehung am ruhenden Overlay – das sähe wie Parallaxe aus.
    inner = cv2.erode(mask, EDGE_KERNEL)
    corners = cv2.goodFeaturesToTrack(before, maxCorners=160, qualityLevel=0.01, minDistance=6, mask=inner)
    if corners is None:
        return None
    # Absolute Mindest-Struktur: Auf einfarbigen Wänden oder Himmel findet goodFeaturesToTrack sonst
    # Kompressionsrauschen, dessen Bewegung zufällig ist.
    strength = cv2.cornerMinEigenVal(before, 3)
    xy = np.clip(corners.reshape(-1, 2).round().astype(int), 0, [before.shape[1] - 1, before.shape[0] - 1])
    corners = corners[strength[xy[:, 1], xy[:, 0]] >= MIN_CORNER_STRENGTH]
    if len(corners) < MIN_TRACKS:
        return None
    lk = dict(winSize=(21, 21), maxLevel=4)
    target, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, corners, None, **lk)
    if target is None or ok is None:
        return None
    back, ok_back, _ = cv2.calcOpticalFlowPyrLK(after, before, target, None, **lk)
    if back is None or ok_back is None:
        return None
    reliable = (ok.ravel() == 1) & (ok_back.ravel() == 1) & (np.linalg.norm(back - corners, axis=2).ravel() < 1.0)
    if reliable.sum() < max(MIN_TRACKS, 0.35 * len(corners)):
        return None
    start, end = corners[reliable].reshape(-1, 2), target[reliable].reshape(-1, 2)
    h, w = before.shape[:2]
    inside = (end[:, 0] >= 0) & (end[:, 0] < w) & (end[:, 1] >= 0) & (end[:, 1] < h)
    start, end = start[inside], end[inside]
    if len(start) < MIN_TRACKS:
        return None
    spread_x, spread_y = np.ptp(start, axis=0)
    if spread_x < 0.30 * w or spread_y < 0.15 * h:
        return None
    return start, end


def coherent_residual(points: np.ndarray, residuals: np.ndarray, size: tuple[int, int],
                      grid: tuple[int, int] = (4, 3), min_points: int = 4) -> float | None:
    """Parallaxe-Rest, der in mindestens zwei Bildregionen einheitlich auftritt.

    Laufen verschiebt ganze Bereiche (Boden, nahe Wände) gegenüber dem Rest – das zeigt sich
    als hoher Median in mehreren Zellen. Einzelne falsch verfolgte Punkte an Verdeckungskanten
    oder bewegte Gegner heben dagegen nur einzelne Werte, nicht den Median ganzer Regionen.
    """
    w, h = size
    cx = np.clip((points[:, 0] / w * grid[0]).astype(int), 0, grid[0] - 1)
    cy = np.clip((points[:, 1] / h * grid[1]).astype(int), 0, grid[1] - 1)
    medians = []
    for key in set(zip(cx.tolist(), cy.tolist(), strict=True)):
        sel = (cx == key[0]) & (cy == key[1])
        if sel.sum() >= min_points:
            medians.append(float(np.median(residuals[sel])))
    if len(medians) < 2:
        return None
    return sorted(medians, reverse=True)[1]


@dataclass
class PairMotion:
    rotation_dps: float
    translation_dps: float
    tracks: int
    direction: np.ndarray | None = None  # Laufrichtung (Kamera: x rechts, y unten, z vorne)


def essential_inliers(start: np.ndarray, end: np.ndarray, camera: Camera) -> tuple[np.ndarray, np.ndarray | None] | None:
    """(Inlier-Maske, Laufrichtung) einer gemeinsamen Kamerabewegung (Drehung + Verschiebung).

    Punkte, die zu keiner gemeinsamen Bewegung passen (falsch verfolgt an Verdeckungskanten,
    flimmernde Texturen, Partikel, bewegte Gegner), fallen raus.
    """
    # Ohne nennenswerte Bildbewegung ist die Essential-Matrix nicht bestimmt (und auch nicht nötig)
    if len(start) < 8 or np.median(np.linalg.norm(end - start, axis=1)) < 0.4:
        return None
    pp = ((camera.width - 1) / 2, (camera.height - 1) / 2)
    try:
        essential, inliers = cv2.findEssentialMat(start, end, focal=camera.focal, pp=pp,
                                                  method=cv2.RANSAC, prob=0.999, threshold=0.75)
        if essential is None or essential.shape != (3, 3) or inliers is None or inliers.sum() < MIN_TRACKS:
            return None
        _, _, t, _ = cv2.recoverPose(essential, start, end, focal=camera.focal, pp=pp, mask=inliers.copy())
    except cv2.error:
        return None
    t = t.ravel()
    norm = np.linalg.norm(t)
    return inliers.ravel() == 1, (t / norm if norm > 0 else None)


def direction_label(t: np.ndarray | None) -> Direction | None:
    if t is None:
        return None
    x, y, z = np.abs(t)
    if y >= 0.6:
        return "vertical"   # Sprung, Fall
    # Winkel in der Bodenebene: 0° = vorwärts, 90° = seitlich; Diagonale als gleich breites Band
    angle = float(np.degrees(np.arctan2(x, z)))
    if angle < DIAGONAL_BAND[0]:
        return "forward"    # W/S
    if angle > DIAGONAL_BAND[1]:
        return "lateral"    # A/D
    return "diagonal"       # z.B. W+D


def _drop_static_points(start: np.ndarray, end: np.ndarray, rotation: np.ndarray, residuals: np.ndarray,
                        camera: Camera):
    """Entfernt Punkte, die stillstehen, obwohl sich die Kamera deutlich dreht.

    Weltpunkte bewegen sich bei einer Drehung im Bild ungefähr so weit, wie die Drehung vorhersagt
    (Laufen ändert das nur nach oben oder unten, aber nicht auf null). Bleibt ein Punkt stehen, gehört
    er zu Waffenmodell, Arm oder HUD. Ohne diesen Schritt erscheint die ganze Drehung als Parallaxe –
    in echten Aufnahmen war die "Körperbewegung" bei Flicks so ≈ 90 % der Drehgeschwindigkeit.
    """
    predicted = camera.project(camera.bearings(start) @ rotation.T)
    expected = np.linalg.norm(predicted - start, axis=1)
    if np.median(expected) < STATIC_CHECK_PX:
        return start, end, rotation, residuals
    actual = np.linalg.norm(end - start, axis=1)
    world = actual >= STATIC_SHARE * expected
    if world.all() or world.sum() < MIN_TRACKS:
        return start, end, rotation, residuals
    start, end = start[world], end[world]
    rotation, residuals = robust_rotation(camera.bearings(start), camera.bearings(end))
    return start, end, rotation, residuals


def measure_pair(before: np.ndarray, after: np.ndarray, dt: float, camera: Camera, mask: np.ndarray) -> PairMotion | None:
    """Kameradrehung und Parallaxe-Rest zwischen zwei Szenen-Frames (oder None, wenn unsicher)."""
    if not 0 < dt <= MAX_PAIR_GAP:
        return None
    tracked = track_points(before, after, mask)
    if tracked is None:
        return None
    start, end = tracked
    consistent = essential_inliers(start, end, camera)
    direction = None
    if consistent is not None:
        keep, direction = consistent
        start, end = start[keep], end[keep]
    rotation, residuals = robust_rotation(camera.bearings(start), camera.bearings(end))
    start, end, rotation, residuals = _drop_static_points(start, end, rotation, residuals, camera)
    translation = coherent_residual(start, residuals, (camera.width, camera.height))
    if translation is None or translation / dt > 400:  # zu wenig Punkte bzw. physikalisch unplausibel
        return None
    return PairMotion(rotation_angle(rotation) / dt, translation / dt, len(start),
                      direction if translation / dt >= 4.0 else None)


def _dft_size(n: int) -> int:
    """Größte gerade Länge ≤ n, die OpenCV ohne Auffüllen transformiert."""
    for k in range(n - n % 2, 0, -2):
        if cv2.getOptimalDFTSize(k) == k:
            return k
    return 0


def viewmodel_speed(before: np.ndarray, after: np.ndarray, dt: float) -> float | None:
    """Dominante Verschiebung im Waffenbereich (Waffenbereich-Breiten pro Sekunde)."""
    if not 0 < dt <= MAX_PAIR_GAP or before.shape != after.shape:
        return None
    # phaseCorrelate füllt intern auf eine "optimale" DFT-Größe auf. Ist die ungerade, meldet es selbst
    # für identische Bilder 0,5 px Verschiebung – das sähe wie Waffen-Wippen (= Laufen) aus.
    h, w = _dft_size(before.shape[0]), _dft_size(before.shape[1])
    if h < 8 or w < 8:
        return None
    before, after = before[:h, :w], after[:h, :w]
    window = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(before.astype(np.float32), after.astype(np.float32), window)
    return float(np.hypot(dx, dy) / before.shape[1] / dt)


def mark_follow_ups(events: list[dict]) -> None:
    """Setzt `follow_up` für eigene Schüsse, die kurz nach dem vorigen eigenen Schuss fallen.

    Bei Folgeschüssen einer Salve stören Rückstoß (Kamera-Kick), Mündungsfeuer und Einschläge die
    Messung, und viele Spieler laufen dabei schon wieder los. Sicher beurteilen lässt sich nur der
    erste Schuss – genau der, um den es beim Counter-Strafing geht.
    """
    previous = float("-inf")
    for e in sorted((e for e in events if e.get("own")), key=lambda e: e["time"]):
        e["follow_up"] = e["time"] - previous <= BURST_GAP
        previous = e["time"]


def recoil_thresholds(thr: Thresholds) -> Thresholds:
    """Schwellen für Folgeschüsse: "in Bewegung" erst bei deutlich mehr Parallaxe, dazwischen unklar."""
    moving = max(2 * thr.moving_translation_dps, thr.moving_translation_dps + RECOIL_MARGIN_DPS)
    return replace(thr, moving_translation_dps=moving, moving_bob=None, still_bob=None)


def body_motion(translation_dps: float | None, rotation_dps: float | None, thr: Thresholds) -> float | None:
    """Parallaxe-Rest abzüglich des Anteils, der bei schneller Mausbewegung nur durchschlägt."""
    if translation_dps is None:
        return None
    return max(0.0, translation_dps - thr.rotation_leak * (rotation_dps or 0.0))


def classify_movement(translation_dps: float | None, bob: float | None, thr: Thresholds,
                      rotation_dps: float | None = None) -> Movement:
    translation_dps = body_motion(translation_dps, rotation_dps, thr)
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
    # Die Bildmessung entscheidet, wenn sie eindeutig ist. Das Waffen-Wippen hilft nur im Graubereich
    # oder ohne Bildmessung: Nachlade-, Zieh- und Inspect-Animationen sowie das Nachschwingen nach
    # einem Counter-Strafe sehen sonst wie Laufen aus.
    if by_translation in ("moving", "still"):
        return by_translation
    if by_bob in ("moving", "still"):
        return by_bob
    return "unclear"


# --------------------------------------------------------------------------
# Einrichtung pro Video und Frame-Stichproben
# --------------------------------------------------------------------------
@dataclass
class ShotSetup:
    """Alles, was die Schussanalyse über das Video wissen muss (siehe hud_detect.prepare_setup)."""

    geometry: FrameGeometry
    weapon_roi: ROI
    ammo_roi: ROI
    minimap_roi: ROI
    killfeed_roi: ROI
    hfov_deg: float
    static_mask: np.ndarray | None = None
    sources: dict = field(default_factory=dict)

    def camera(self) -> Camera:
        return Camera(*self.geometry.scene_size, self.hfov_deg)

    def mask(self) -> np.ndarray:
        return scene_mask([self.minimap_roi, self.killfeed_roi, self.weapon_roi, self.ammo_roi],
                          self.geometry.scene_size, self.static_mask)


@dataclass
class Sample:
    pts: float
    scene: np.ndarray
    weapon: np.ndarray | None = None
    ammo: np.ndarray | None = None        # grauer, kleiner Munitionsausschnitt (Sprungmaß)
    ammo_value: int | None = None         # gelesener Magazinstand
    thumb: np.ndarray | None = None       # kleines Farbbild für die Schussliste
    extra: dict = field(default_factory=dict)


def _resized(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    height = max(8, int(round(width * h / max(1, w))))
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def make_sample(pts: float, frame: np.ndarray, setup: ShotSetup, thumbs: bool = False, read_ammo: bool = True) -> Sample:
    content = setup.geometry.crop(frame)
    gray = cv2.cvtColor(content, cv2.COLOR_BGR2GRAY)
    ammo_color = crop_roi(content, setup.ammo_roi)
    if ammo_color.shape[0] > AMMO_MAX_HEIGHT:
        scale = AMMO_MAX_HEIGHT / ammo_color.shape[0]
        ammo_color = cv2.resize(ammo_color, (max(1, int(ammo_color.shape[1] * scale)), AMMO_MAX_HEIGHT),
                                interpolation=cv2.INTER_AREA)
    size = setup.geometry.scene_size
    return Sample(
        pts=pts,
        scene=cv2.resize(gray, size, interpolation=cv2.INTER_AREA),
        weapon=_resized(crop_roi(gray, setup.weapon_roi), WEAPON_WIDTH),
        ammo=_resized(cv2.cvtColor(ammo_color, cv2.COLOR_BGR2GRAY), 120),
        ammo_value=read_magazine(ammo_color) if read_ammo else None,
        thumb=cv2.resize(content, size, interpolation=cv2.INTER_AREA) if thumbs else None,
    )


def walk_windows(
    info: VideoInfo,
    times: list[float],
    make: Callable[[float, np.ndarray], Sample],
    on_window: Callable[[int, float, list[Sample]], None],
    before: float = PRE_WINDOW + PAIR_SPACING,
    after: float = POST_WINDOW,
    interval: float = SAMPLE_INTERVAL,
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
                if pts < earliest or pts - last_sample < interval * 0.8:
                    continue
                ok, frame = capture.retrieve()
                if not ok or frame is None:
                    continue
                samples.append(make(pts, frame))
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


# --------------------------------------------------------------------------
# Auswertung pro Schuss
# --------------------------------------------------------------------------
def _mean_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(cv2.absdiff(a, b)))


def _spike_score(frames: list[np.ndarray], pre_count: int, floor: float) -> float | None:
    """Größte Änderung zwischen aufeinanderfolgenden Frames nach dem Schuss relativ zum Rauschen davor."""
    if pre_count < 2 or len(frames) - pre_count < 1:
        return None
    diffs = [_mean_diff(a, b) for a, b in zip(frames, frames[1:], strict=False)]
    baseline = float(np.median(diffs[: pre_count - 1]))
    after = max(diffs[pre_count - 1 :])
    return after / max(baseline, floor)


def _partner(samples: list[Sample], end: Sample) -> Sample | None:
    """Das direkt vorhergehende Frame (bei 60 fps 17 ms, bei 30 fps 33 ms vor `end`).

    So kurz wie möglich, damit ein Stopp kurz vor dem Schuss nicht von älteren Frames
    überdeckt wird. Die Rate (°/s) hängt nicht vom Abstand ab.
    """
    options = [s for s in samples if MIN_PAIR_GAP <= end.pts - s.pts <= MAX_PAIR_GAP]
    return max(options, key=lambda s: s.pts) if options else None


def _pair_motion(samples: list[Sample], end: Sample, camera: Camera, mask: np.ndarray) -> tuple[PairMotion | None, Sample | None]:
    start = _partner(samples, end)
    if start is None:
        return None, None
    return measure_pair(start.scene, end.scene, end.pts - start.pts, camera, mask), start


def evaluate_movement(t: float, samples: list[Sample], camera: Camera, mask: np.ndarray, thr: Thresholds) -> dict:
    """Bewegung unmittelbar vor dem Schuss – das letzte messbare Bildpaar entscheidet."""
    event: dict = {
        "movement": "unclear", "rotation_dps": None, "translation_dps": None, "viewmodel": None,
        "flick": None, "direction": None, "stopped_ms": None, "pair_end_ms": None, "tracks": None,
    }
    pre = [s for s in samples if t - PRE_WINDOW <= s.pts <= t - GUARD]
    motion = end = start = None
    for candidate in reversed(pre[-3:]):  # neuestes Frame zuerst, max. zwei Ersatzversuche
        if t - candidate.pts > LATEST_PAIR_END:
            break
        motion, start = _pair_motion(pre, candidate, camera, mask)
        if motion is not None:
            end = candidate
            break
    if motion is None or end is None or start is None:
        return event
    bob = viewmodel_speed(start.weapon, end.weapon, end.pts - start.pts) if start.weapon is not None else None
    if motion.rotation_dps >= BOB_MAX_ROTATION:
        # Bei schneller Mausbewegung zieht der Hintergrund im Waffenbereich mit – das Wippen ist dann
        # nicht messbar. Laufen erkennt in dem Fall die Parallaxe.
        bob = None
    event.update(
        rotation_dps=round(motion.rotation_dps, 1),
        translation_dps=round(motion.translation_dps, 1),
        viewmodel=None if bob is None else round(bob, 3),
        flick=motion.rotation_dps >= thr.flick_dps,
        pair_end_ms=round((t - end.pts) * 1000),
        tracks=motion.tracks,
    )
    event["movement"] = classify_movement(motion.translation_dps, bob, thr, motion.rotation_dps)
    if event["movement"] == "moving":
        # Richtung: letztes Paar plus die älteren Paare im Fenster, solange dort auch Bewegung war.
        # Einzelne Bildpaare streuen um ±20°, der Mittelwert ist deutlich stabiler.
        directions = [motion.direction] if motion.direction is not None else []
        cursor = start
        for _ in range(DIRECTION_PAIRS - 1):
            earlier, before = _pair_motion(pre, cursor, camera, mask)
            if earlier is None or before is None or \
                    classify_movement(earlier.translation_dps, None, thr, earlier.rotation_dps) != "moving":
                break
            if earlier.direction is not None:
                directions.append(earlier.direction)
            cursor = before
        if directions:
            ref = directions[0]
            mean = np.mean([d if np.dot(d, ref) >= 0 else -d for d in directions], axis=0)
            event["direction"] = direction_label(mean / max(float(np.linalg.norm(mean)), 1e-9))
    elif event["movement"] == "still":
        # Wie lange vor dem Schuss war der Stopp? Ältere Paare nur dafür, nicht für das Urteil
        cursor = start
        for _ in range(4):
            earlier, before = _pair_motion(pre, cursor, camera, mask)
            if earlier is None or before is None:
                break
            if classify_movement(earlier.translation_dps, None, thr, earlier.rotation_dps) == "moving":
                event["stopped_ms"] = round((t - cursor.pts) * 1000)
                break
            cursor = before
    return event


def _spike(t: float, samples: list[Sample]) -> float | None:
    pre = [s for s in samples if t - PRE_WINDOW <= s.pts <= t - GUARD][-3:]
    post = [s for s in samples if t - GUARD < s.pts <= t + 0.14]
    if len(pre) < 2 or not post:
        return None
    window = pre + post
    scores = [x for x in (_spike_score([s.weapon for s in window], len(pre), WEAPON_FLOOR),
                          _spike_score([s.ammo for s in window], len(pre), AMMO_FLOOR)) if x is not None]
    return round(max(scores), 2) if scores else None


@dataclass
class ShotAnalysis:
    events: list[dict]
    steps: list[AmmoStep]
    readable_ratio: float      # Anteil der Geräusche mit lesbarer Munitionsanzeige
    ammo_readings: int
    av_offset: float = 0.0     # ausgeglichener Ton-Bild-Versatz in s (positiv = Ton zu spät)
    sync_support: int = 0      # Munitionsschritte, die den Versatz stützen


def analyze_shots(
    info: VideoInfo,
    times: list[float],
    setup: ShotSetup,
    thresholds: Thresholds | None = None,
    *,
    own_mode: str = "ammo",
    thumbnail_dir: Path | None = None,
    max_thumbnails: int = 400,
    progress: Callable[[float], None] | None = None,
) -> ShotAnalysis:
    """Wertet jeden Zeitpunkt in `times` aus (Reihenfolge = Eingabe).

    own_mode "ammo": eigener Schuss nur bei fallender Munition (Standard). Ist der Ton gegenüber
    dem Bild versetzt (typisch bei Bildschirmaufnahmen), wird der Versatz an den Munitionswechseln
    gemessen und die Auswertung mit korrigierten Zeiten wiederholt – sonst würden eigene Schüsse
    nicht bestätigt und die Bewegung im falschen Moment gemessen. Die Zeiten der Ergebnisse sind
    dann Bildzeiten.
    own_mode "spike": Notfall ohne lesbare Anzeige – Sprung im Waffen-/Munitionsbereich (experimentell,
    zählt auch Nachladen).
    """
    thr = thresholds or Thresholds()
    report = progress or (lambda _f: None)
    analysis, thumbs = _analyze_pass(info, times, setup, thr, own_mode, thumbnail_dir is not None,
                                     lambda f: report(0.6 * f))
    if own_mode != "spike":
        offset, support = estimate_sync(times, analysis.steps)
        if offset is not None and abs(offset) > SYNC_TOLERANCE:
            shifted = [t - offset for t in times]
            analysis, thumbs = _analyze_pass(info, shifted, setup, thr, own_mode, thumbnail_dir is not None,
                                             lambda f: report(0.6 + 0.4 * f))
            analysis.av_offset, analysis.sync_support = offset, support
    report(1.0)

    if thumbnail_dir is not None:
        thumbnail_dir.mkdir(parents=True, exist_ok=True)
        saved = 0
        for i, event in enumerate(analysis.events):
            if event["own"] and i in thumbs and saved < max_thumbnails:
                name = f"s{i:04d}.jpg"
                (thumbnail_dir / name).write_bytes(thumbs[i])
                event["thumb"] = name
                saved += 1
    return analysis


def _analyze_pass(
    info: VideoInfo,
    times: list[float],
    setup: ShotSetup,
    thr: Thresholds,
    own_mode: str,
    with_thumbs: bool,
    progress: Callable[[float], None],
) -> tuple[ShotAnalysis, dict[int, bytes]]:
    """Ein Durchgang über alle Zeitpunkte. Thumbnails sind nach Index in `analysis.events` sortiert."""
    camera = setup.camera()
    mask = setup.mask()
    events: list[dict | None] = [None] * len(times)
    readings: dict[float, int | None] = {}
    thumbs: dict[int, bytes] = {}  # sofort als JPEG, damit tausende Kandidaten keinen Speicher fressen

    def on_window(index: int, t: float, samples: list[Sample]) -> None:
        event = {"time": round(t, 3), **evaluate_movement(t, samples, camera, mask, thr), "own_score": _spike(t, samples)}
        for s in samples:
            readings.setdefault(round(s.pts, 4), s.ammo_value)
        if with_thumbs:
            before = [s for s in samples if s.pts <= t - GUARD and s.thumb is not None]
            if before:
                ok, buf = cv2.imencode(".jpg", before[-1].thumb, [cv2.IMWRITE_JPEG_QUALITY, 72])
                if ok:
                    thumbs[index] = buf.tobytes()
        events[index] = event

    walk_windows(info, times, lambda pts, frame: make_sample(pts, frame, setup, thumbs=with_thumbs),
                 on_window, progress=progress)

    series = sorted(readings.items())
    steps = ammo_steps(series)
    pts_list = [p for p, _ in series]

    def window_values(t: float, lo: float, hi: float) -> list[int]:
        a, b = bisect.bisect_left(pts_list, t + lo), bisect.bisect_right(pts_list, t + hi)
        return [v for _, v in series[a:b] if v is not None]

    readable = [len(window_values(t, -PRE_WINDOW, -GUARD)) >= 1 and len(window_values(t, 0.0, POST_WINDOW)) >= 1
                for t in times]
    confirmations = confirm_shots(times, steps, readable)
    for i, (event, confirmation) in enumerate(zip(events, confirmations, strict=True)):
        if event is None:
            continue
        before = window_values(times[i], -PRE_WINDOW, -GUARD)
        after = window_values(times[i], 0.1, POST_WINDOW)
        event["ammo"] = [before[-1] if before else None, max(set(after), key=after.count) if after else None]
        if own_mode == "spike":
            event["own"] = None if event["own_score"] is None else event["own_score"] >= thr.own_shot_score
            event["ammo_change"] = confirmation["ammo_change"]
        else:
            event["own"] = confirmation["own"]
            event["ammo_change"] = confirmation["ammo_change"]

    kept = [i for i, e in enumerate(events) if e is not None]
    analysis = ShotAnalysis(
        events=[events[i] for i in kept],
        steps=steps,
        readable_ratio=sum(readable) / len(readable) if readable else 0.0,
        ammo_readings=sum(1 for _, v in series if v is not None),
    )
    return analysis, {pos: thumbs[i] for pos, i in enumerate(kept) if i in thumbs}
