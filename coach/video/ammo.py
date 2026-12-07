"""Munitionsanzeige lesen und eigene Schüsse über fallende Munition bestätigen.

Ein Schussgeräusch zählt nur als eigener Schuss, wenn die Munition im Magazin direkt
danach sinkt. Steigt sie (Nachladen) oder springt sie stark (Waffenwechsel), ist es kein
Schuss. Ist die Anzeige unlesbar, bleibt der Schuss unbestätigt statt geraten.

Der Ziffernleser ist ein kleiner Nächste-Nachbarn-Klassifikator auf HOG-Merkmalen. Die
Prototypen stammen aus vielen serifenlosen Schriften mit Verzerrungen (schmal, unscharf,
niedrige Auflösung) und liegen in `digit_model.npz` (erzeugt mit scripts/build_digit_model.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

GLYPH_SIZE = (24, 32)  # Breite, Höhe des normierten Zeichens
MODEL_PATH = Path(__file__).with_name("digit_model.npz")
MIN_SIMILARITY = 0.85   # Kosinus-Ähnlichkeit zum nächsten Prototyp (Rauschflecken liegen meist < 0,8)
MIN_MARGIN = 0.02       # Abstand zur zweitbesten Ziffer
MIN_CONTRAST = 35       # Mindest-Helligkeitssprung der Schrift gegenüber dem Hintergrund
MIN_CORE = 185          # HUD-Schrift ist im Kern sehr hell (weiß, bei wenig Munition rot)
MIN_RING_CONTRAST = 50  # … und deutlich heller als ihre direkte Umgebung

CELL = (6, 8)          # Zellgröße (Breite, Höhe) → 4×4 Zellen
BINS = 9


def hog(img: np.ndarray) -> np.ndarray:
    """Histogram of Oriented Gradients (vorzeichenlose Richtungen, 2×2-Blocknormierung).

    Eigene Implementierung, weil cv2.HOGDescriptor nicht in jeder OpenCV-Version enthalten ist.
    """
    f = img.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(gx, gy)
    ang = np.mod(np.degrees(np.arctan2(gy, gx)), 180.0)
    pos = ang / (180.0 / BINS)
    lo = np.floor(pos).astype(int) % BINS
    hi = (lo + 1) % BINS
    w_hi = pos - np.floor(pos)
    cw, ch = CELL
    ny, nx = img.shape[0] // ch, img.shape[1] // cw
    hist = np.zeros((ny, nx, BINS), dtype=np.float32)
    cy = (np.arange(img.shape[0]) // ch).clip(0, ny - 1)[:, None].repeat(img.shape[1], 1)
    cx = (np.arange(img.shape[1]) // cw).clip(0, nx - 1)[None, :].repeat(img.shape[0], 0)
    np.add.at(hist, (cy, cx, lo), mag * (1 - w_hi))
    np.add.at(hist, (cy, cx, hi), mag * w_hi)
    blocks = []
    for by in range(ny - 1):
        for bx in range(nx - 1):
            block = hist[by : by + 2, bx : bx + 2].ravel()
            block = block / np.sqrt(np.sum(block**2) + 1e-6)
            block = np.minimum(block, 0.2)
            blocks.append(block / np.sqrt(np.sum(block**2) + 1e-6))
    return np.concatenate(blocks)


# --------------------------------------------------------------------------
# Zeichen → Merkmale (wird auch beim Training verwendet)
# --------------------------------------------------------------------------
def glyph_features(binary: np.ndarray) -> np.ndarray:
    """Eng zugeschnittenes Binärbild eines Zeichens → normierter HOG-Vektor."""
    h, w = binary.shape[:2]
    gw, gh = GLYPH_SIZE
    scale = min((gw - 4) / max(w, 1), (gh - 4) / max(h, 1))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    small = cv2.resize(binary, size, interpolation=cv2.INTER_AREA)
    canvas = np.zeros((gh, gw), dtype=np.uint8)
    y0, x0 = (gh - size[1]) // 2, (gw - size[0]) // 2
    canvas[y0 : y0 + size[1], x0 : x0 + size[0]] = small
    features = hog(canvas)
    return features / max(float(np.linalg.norm(features)), 1e-6)


@lru_cache
def _model() -> tuple[np.ndarray, np.ndarray]:
    data = np.load(MODEL_PATH)
    return data["prototypes"].astype(np.float32), data["labels"].astype(np.int64)


def classify_glyph(binary: np.ndarray, k: int = 5) -> tuple[int, float, float]:
    """(Ziffer, Ähnlichkeit zum nächsten Prototyp, Abstand zur zweitbesten Ziffer)."""
    prototypes, labels = _model()
    sims = prototypes @ glyph_features(binary)
    best = np.argsort(sims)[::-1][:k]
    votes = np.zeros(10, dtype=np.float32)
    for i in best:
        votes[labels[i]] += sims[i]
    digit = int(np.argmax(votes))
    per_digit = np.full(10, -1.0, dtype=np.float32)
    np.maximum.at(per_digit, labels, sims)
    others = np.delete(per_digit, digit)
    return digit, float(per_digit[digit]), float(per_digit[digit] - others.max())


# --------------------------------------------------------------------------
# Zahl in einem Bildausschnitt finden und lesen
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class NumberReading:
    value: int
    box: tuple[int, int, int, int]  # x, y, w, h im Ausschnitt
    height: int
    confidence: float


def text_mask(crop_bgr: np.ndarray, max_glyph: int | None = None) -> np.ndarray:
    """Helle, schmale Strukturen (Schrift), unabhängig von Farbe und Hintergrundhelligkeit."""
    v = crop_bgr.max(axis=2) if crop_bgr.ndim == 3 else crop_bgr
    k = max(5, int(max_glyph or crop_bgr.shape[0] * 0.6)) | 1
    tophat = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    if int(tophat.max()) < MIN_CONTRAST:
        return np.zeros_like(tophat)
    level, _ = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask = cv2.threshold(tophat, max(level, MIN_CONTRAST * 0.6), 255, cv2.THRESH_BINARY)
    return mask


def _bright_enough(v: np.ndarray, labels: np.ndarray, i: int, box: tuple[int, int, int, int]) -> bool:
    """Kern hell, Umgebung deutlich dunkler – typisch für HUD-Schrift, untypisch für Texturflecken."""
    x, y, w, h = box
    pad = max(2, h // 6)
    y0, y1, x0, x1 = max(0, y - pad), min(v.shape[0], y + h + pad), max(0, x - pad), min(v.shape[1], x + w + pad)
    region = labels[y0:y1, x0:x1] == i
    values = v[y0:y1, x0:x1]
    core = values[region]
    ring = values[~region & (cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)]
    if core.size == 0 or ring.size == 0:
        return False
    core_level = float(np.percentile(core, 90))
    return core_level >= MIN_CORE and core_level - float(np.median(ring)) >= MIN_RING_CONTRAST


def _components(mask: np.ndarray, v: np.ndarray | None = None,
                min_rel_height: float = 0.2) -> list[tuple[int, int, int, int, np.ndarray]]:
    h_img = mask.shape[0]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if h < max(7, min_rel_height * h_img) or area < 0.10 * w * h or w > 2.2 * h:
            continue
        if v is not None and not _bright_enough(v, labels, i, (x, y, w, h)):
            continue
        glyph = np.where(labels[y : y + h, x : x + w] == i, 255, 0).astype(np.uint8)
        if w > 0.95 * h:  # zwei aneinanderklebende Ziffern
            half = w // 2
            comps.append((x, y, half, h, glyph[:, :half]))
            comps.append((x + half, y, w - half, h, glyph[:, half:]))
        else:
            comps.append((x, y, w, h, glyph))
    return sorted(comps, key=lambda c: c[0])


def _groups(comps: list) -> list[list]:
    groups: list[list] = []
    for c in comps:
        if groups:
            last = groups[-1][-1]
            ref_h = max(last[3], c[3])
            same_size = abs(last[3] - c[3]) <= 0.15 * ref_h
            aligned = abs(last[1] - c[1]) <= 0.15 * ref_h and abs((last[1] + last[3]) - (c[1] + c[3])) <= 0.15 * ref_h
            gap = c[0] - (last[0] + last[2])
            if same_size and aligned and gap <= 0.8 * ref_h:
                groups[-1].append(c)
                continue
        groups.append([c])
    return groups


def read_numbers(crop_bgr: np.ndarray, search: bool = False) -> list[NumberReading]:
    """Alle sicher lesbaren Zahlen im Ausschnitt (größte zuerst).

    search=True für große Suchbereiche, in denen Ziffern nur einen kleinen Teil der Höhe einnehmen.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return []
    v = crop_bgr.max(axis=2) if crop_bgr.ndim == 3 else crop_bgr
    if search:
        mask = text_mask(crop_bgr, max_glyph=int(crop_bgr.shape[0] * 0.5))
        comps = _components(mask, v, min_rel_height=0.04)
    else:
        comps = _components(text_mask(crop_bgr), v)
    readings = []
    for group in _groups(comps):
        if len(group) > 3:  # Magazin- und Reservezahlen haben höchstens 3 Stellen
            continue
        digits, sims = [], []
        for _, _, _, _, glyph in group:
            digit, sim, margin = classify_glyph(glyph)
            if sim < MIN_SIMILARITY or margin < MIN_MARGIN:
                break
            digits.append(str(digit))
            sims.append(sim)
        else:
            x0 = group[0][0]
            y0 = min(c[1] for c in group)
            x1 = max(c[0] + c[2] for c in group)
            y1 = max(c[1] + c[3] for c in group)
            height = int(np.median([c[3] for c in group]))
            readings.append(NumberReading(int("".join(digits)), (x0, y0, x1 - x0, y1 - y0), height, min(sims)))
    return sorted(readings, key=lambda r: r.height, reverse=True)


def read_magazine(crop_bgr: np.ndarray) -> int | None:
    """Größte Zahl im Munitionsbereich = Magazinstand (die Reserve ist kleiner gesetzt)."""
    readings = read_numbers(crop_bgr)
    if not readings:
        return None
    top = readings[0]
    # Zwei gleich große Zahlen → unklar, welche das Magazin ist
    if len(readings) > 1 and readings[1].height >= 0.9 * top.height:
        left = min(readings[:2], key=lambda r: r.box[0])
        return left.value
    return top.value


# --------------------------------------------------------------------------
# Zeitreihe → Munitionsänderungen → Schüsse bestätigen
# --------------------------------------------------------------------------
MAX_STEP_GAP = 0.2       # Lücke zwischen letztem alten und erstem neuen Wert (sonst unsicher)
SYNC_BEFORE = 0.06       # Ton darf etwas vor der Anzeige liegen …
SYNC_AFTER = 0.04        # … oder minimal danach (Aufnahme-Versatz)
MAX_SHOTS_PER_STEP = 5   # größere Sprünge nach unten = Waffenwechsel
SYNC_RANGE = 0.25        # größter Ton-Bild-Versatz, nach dem gesucht wird (s)
SYNC_TOLERANCE = 0.03    # kleinere Versätze deckt das Zuordnungsfenster ab


@dataclass(frozen=True)
class AmmoStep:
    before_time: float   # letzter Zeitpunkt mit altem Wert
    time: float          # erster Zeitpunkt mit neuem Wert
    old: int
    new: int

    @property
    def kind(self) -> str:
        drop = self.old - self.new
        if drop < 0:
            return "reload"
        return "shot" if drop <= MAX_SHOTS_PER_STEP else "switch"


def ammo_steps(series: list[tuple[float, int | None]], confirm: int = 2) -> list[AmmoStep]:
    """Stabile Wertänderungen: ein neuer Wert zählt erst, wenn er `confirm`-mal hintereinander gelesen wird."""
    steps: list[AmmoStep] = []
    stable: int | None = None
    stable_time = float("-inf")
    pending: int | None = None
    pending_time = 0.0
    pending_count = 0
    for t, value in sorted(series, key=lambda x: x[0]):
        if value is None:
            continue
        if stable is None:
            stable, stable_time = value, t
            continue
        if value == stable:
            stable_time, pending, pending_count = t, None, 0
            continue
        if value == pending:
            pending_count += 1
        else:
            pending, pending_time, pending_count = value, t, 1
        if pending_count >= confirm:
            if pending_time - stable_time <= MAX_STEP_GAP:
                steps.append(AmmoStep(stable_time, pending_time, stable, pending))
            stable, stable_time, pending, pending_count = pending, t, None, 0
    return steps


def confirm_shots(times: list[float], steps: list[AmmoStep], readable: list[bool]) -> list[dict]:
    """Ordnet Schussgeräusche den Munitionsänderungen zu.

    Ergebnis pro Geräusch: own (True/False/None), ammo_change ("shot", "reload", "switch" oder None).
    Ein Abwärtsschritt um k bestätigt höchstens k Geräusche (die zeitlich nächsten). So kann ein
    einzelner Schuss keine Kette fremder Geräusche mitziehen.
    """
    result = [{"own": None if not readable[i] else False, "ammo_change": None} for i in range(len(times))]
    for step in steps:
        lo, hi = step.before_time - SYNC_BEFORE, step.time + SYNC_AFTER
        near = sorted((abs(t - (step.before_time + step.time) / 2), i) for i, t in enumerate(times) if lo <= t <= hi)
        if step.kind == "shot":
            for _, i in near[: step.old - step.new]:
                result[i] = {"own": True, "ammo_change": "shot"}
        else:
            for _, i in near:
                if result[i]["own"] is not True:
                    result[i] = {"own": False, "ammo_change": step.kind}
    return result


def estimate_sync(times: list[float], steps: list[AmmoStep], limit: float = SYNC_RANGE) -> tuple[float | None, int]:
    """Versatz zwischen Ton und Bild: (Geräusch − Munitionswechsel) in Sekunden, positiv = Ton zu spät.

    Bildschirmaufnahmen (OBS & Co.) haben oft 50–150 ms Versatz zwischen Spielton und Bild. Jeder
    Munitionsschritt um 1 zeigt, wann im Bild geschossen wurde; das eigene Schussgeräusch liegt dann
    bei allen Schritten im selben Abstand, fremde Geräusche verteilen sich zufällig. Liefert
    (Versatz oder None, Anzahl der stützenden Schritte).
    """
    sounds = np.sort(np.asarray(times, float))
    singles = [s for s in steps if s.kind == "shot" and s.old - s.new == 1 and s.time - s.before_time <= MAX_STEP_GAP]
    diffs: list[float] = []
    for step in singles:
        mid = (step.before_time + step.time) / 2
        near = sounds[(sounds >= mid - limit) & (sounds <= mid + limit)]
        diffs.extend((near - mid).tolist())
    if len(singles) < 3 or not diffs:
        return None, 0
    edges = np.arange(-limit, limit + 1e-9, 0.01)
    hist, _ = np.histogram(diffs, edges)
    smooth = np.convolve(hist, np.ones(5), mode="same")  # ±20 ms
    k = int(np.argmax(smooth))
    center = (edges[k] + edges[k + 1]) / 2
    support = [d for d in diffs if abs(d - center) <= 0.025]
    if len(support) < max(3, 0.4 * len(singles)):
        return None, len(support)
    return float(np.median(support)), len(support)
