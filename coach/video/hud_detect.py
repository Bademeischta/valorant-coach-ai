"""Vorbereitung pro Video: Spielbild, HUD-Bereiche, Munitionsanzeige, Sichtfeld, Einblendungen.

Alles wird aus einer Stichprobe der Schussgeräusche gelernt, damit die Analyse ohne
Handarbeit zu Auflösung, Seitenverhältnis (z.B. 1920×1324), HUD-Skalierung und
Linkshänder-Waffenmodell passt:

* **Spielbild:** schwarze Balken werden erkannt und abgeschnitten.
* **Waffe:** Bildzellen, die direkt nach Schussgeräuschen sprunghaft reagieren.
* **Munitionsanzeige:** die Zahl, die bei Schussgeräuschen um 1–3 sinkt (Ziffernleser).
* **Sichtfeld:** der Wert, bei dem Mausdrehungen als reine Drehung erklärbar sind.
* **Statische Einblendungen** (Aufnahme-Wasserzeichen, HUD-Texte) werden von der
  Bewegungsmessung ausgeschlossen, weil sie bei Drehungen wie Bewegung aussehen.
"""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

from coach.config import ROI, Settings
from coach.video.ammo import MAX_SHOTS_PER_STEP, read_numbers
from coach.video.geometry import adapt_roi, crop_roi, detect_content, estimate_hfov, valorant_hfov
from coach.video.probe import VideoInfo
from coach.video.shots import (
    CROSSHAIR_ROI,
    Camera,
    GUARD,
    POST_WINDOW,
    PRE_WINDOW,
    Sample,
    ShotSetup,
    _partner,
    robust_rotation,
    scene_mask,
    track_points,
    walk_windows,
)

FOV_MISMATCH = 6.0        # ° Abweichung von Valorants Regel, ab der die Schätzung aus dem Video gilt
CELL = 5                  # Zellgröße der Reaktionskarte in Pixeln (Szenengröße)
MAX_EVENTS = 80
MIN_EVENTS = 6
MIN_SCORE = 2.5           # mittleres Sprung-Verhältnis, ab dem ein Bereich als sicher gilt
BOTTOM_BAR = 0.86         # darunter liegt die HUD-Leiste
HEAT_PERCENTILE = 70
SEARCH_ROI: ROI = (0.30, 0.70, 1.0, 1.0)   # hier wird die Munitionsanzeige gesucht
SEARCH_MAX_HEIGHT = 200
MIN_AMMO_VOTES = 2
STATIC_TOLERANCE = 6       # Grauwerte: so nah am Median gilt ein Pixel als unverändert
STATIC_SHARE = 0.85        # … in mindestens diesem Anteil der Frames → Overlay, Arm, Waffe
STATIC_TEXTURE = 20.0      # mittlerer Gradient, ab dem eine Stelle Struktur hat
MIN_STATIC_FRAMES = 12
STATIC_CAMERA_FLOW = 2.0   # px Bildbewegung allein durch Drehung → Bildpaar zählt für die Overlay-Erkennung
MAX_STATIC_FRACTION = 0.35


def _grid(size: tuple[int, int]) -> tuple[int, int]:
    return max(8, size[0] // CELL), max(6, size[1] // CELL)


def spike_map(t: float, samples: list[Sample], grid: tuple[int, int]) -> np.ndarray | None:
    """Pro Zelle: größte Änderung direkt nach dem Geräusch / typische Änderung davor."""
    pre = [s for s in samples if t - PRE_WINDOW <= s.pts <= t - GUARD][-3:]
    post = [s for s in samples if t - GUARD < s.pts <= t + 0.14]
    if len(pre) < 2 or not post:
        return None
    frames = [s.scene for s in pre + post]
    diffs = [cv2.resize(cv2.absdiff(a, b).astype(np.float32), grid, interpolation=cv2.INTER_AREA)
             for a, b in zip(frames, frames[1:], strict=False)]
    baseline = np.median(diffs[: len(pre) - 1], axis=0)
    after = np.max(diffs[len(pre) - 1 :], axis=0)
    return np.minimum(after / np.maximum(baseline, 2.0), 12.0)


def _candidate_zone(grid: tuple[int, int]) -> np.ndarray:
    w, h = grid
    zone = np.zeros((h, w), dtype=bool)
    zone[int(0.35 * h) :, :] = True  # Waffe und HUD liegen in der unteren Bildhälfte
    x0, y0, x1, y1 = CROSSHAIR_ROI   # dynamisches Fadenkreuz springt auch beim Schuss
    zone[int(y0 * h) : int(np.ceil(y1 * h)), int(x0 * w) : int(np.ceil(x1 * w))] = False
    return zone


def weapon_from_heat(heat: np.ndarray) -> tuple[ROI | None, float]:
    """Größter stark reagierender Bereich oberhalb der HUD-Leiste = Waffenmodell."""
    h, w = heat.shape
    zone = _candidate_zone((w, h))
    background = float(np.median(heat[zone]))
    binary = ((heat >= max(2.0, 2.0 * background)) & zone).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    best, best_value, best_score = None, 0.0, 0.0
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if area < 3 or centroids[i][1] / h >= BOTTOM_BAR:
            continue
        score = float(heat[labels == i].mean())
        if score >= MIN_SCORE and area * score > best_value:
            best, best_value, best_score = (x, y, bw, bh), area * score, score
    if best is None:
        return None, 0.0
    x, y, bw, bh = best
    x0, y0 = max(0, x - 1), max(0, y - 1)
    x1, y1 = min(w, x + bw + 1), min(h, y + bh + 1)
    return (x0 / w, y0 / h, x1 / w, y1 / h), best_score


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix = max(0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    iy = max(0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = ix * iy
    return inter / max(1, aw * ah + bw * bh - inter)


def ammo_from_votes(boxes: list[tuple[int, int, int, int]], search_size: tuple[int, int]) -> tuple[ROI | None, int]:
    """Position der Zahl, die bei Schüssen am häufigsten um 1–3 sinkt → Munitionsbereich.

    Stimmen werden nach Lage gruppiert (Zahl in derselben Zeile, Mitten nah beieinander) –
    nicht nach festem Raster, weil sich die Mitte beim Ziffernwechsel leicht verschiebt.
    """
    clusters: list[list[tuple[int, int, int, int]]] = []
    for box in boxes:
        cx, cy, h = box[0] + box[2] / 2, box[1] + box[3] / 2, box[3]
        for cluster in clusters:
            ref = cluster[0]
            rcx, rcy = ref[0] + ref[2] / 2, ref[1] + ref[3] / 2
            if abs(cy - rcy) <= 0.5 * h and abs(cx - rcx) <= 1.5 * h and abs(h - ref[3]) <= 0.3 * h:
                cluster.append(box)
                break
        else:
            clusters.append([box])
    if not clusters:
        return None, 0
    best = max(clusters, key=len)
    if len(best) < MIN_AMMO_VOTES:
        return None, len(best)
    sw, sh = search_size
    x0 = min(b[0] for b in best)
    y0 = min(b[1] for b in best)
    x1 = max(b[0] + b[2] for b in best)
    y1 = max(b[1] + b[3] for b in best)
    height = y1 - y0
    # Platz für eine zusätzliche Stelle links/rechts (9 → 10) und etwas Rand oben/unten
    x0, x1 = max(0, x0 - 0.9 * height), min(sw, x1 + 0.9 * height)
    y0, y1 = max(0, y0 - 0.35 * height), min(sh, y1 + 0.35 * height)
    sx0, sy0, sx1, sy1 = SEARCH_ROI
    to_x = lambda v: sx0 + v / sw * (sx1 - sx0)  # noqa: E731
    to_y = lambda v: sy0 + v / sh * (sy1 - sy0)  # noqa: E731
    return (to_x(x0), to_y(y0), to_x(x1), to_y(y1)), len(best)


def _texture(img: np.ndarray) -> np.ndarray:
    base = img.astype(np.float32)
    return cv2.blur(cv2.magnitude(cv2.Sobel(base, cv2.CV_32F, 1, 0), cv2.Sobel(base, cv2.CV_32F, 0, 1)), (5, 5))


def prepare_setup(
    info: VideoInfo,
    candidates: list[float],
    settings: Settings,
    calibration_hfov: float | None = None,
    progress: Callable[[float], None] | None = None,
) -> tuple[ShotSetup, dict]:
    """Ermittelt Spielbild, HUD-Bereiche, Sichtfeld und Einblendungen für ein Video."""
    geometry = detect_content(info)
    aspect, reference = geometry.aspect, settings.hud_reference_aspect
    defaults = {name: adapt_roi(getattr(settings, f"{name}_roi"), aspect, reference)
                for name in ("minimap", "killfeed", "weapon", "ammo")}
    # Sichtfeld nach Valorants Regel; eine Schätzung aus dem Video (oder der Kalibrierung) gilt nur,
    # wenn sie deutlich abweicht – etwa bei gezoomter oder ungewöhnlich skalierter Aufnahme.
    rule_hfov = valorant_hfov(aspect, settings.hfov_deg)
    setup = ShotSetup(geometry, defaults["weapon"], defaults["ammo"], defaults["minimap"], defaults["killfeed"],
                      rule_hfov, sources={"weapon": "config", "ammo": "config", "hfov": "valorant"})
    if calibration_hfov is not None and abs(calibration_hfov - rule_hfov) > FOV_MISMATCH:
        setup.hfov_deg, setup.sources["hfov"] = calibration_hfov, "calibration"
    diagnostics: dict = {"geometry": geometry.to_dict(), "events": 0, "ammo_votes": 0, "static_fraction": None,
                         "hfov_estimate": None, "heat": None}
    if not settings.auto_hud or not candidates:
        return setup, diagnostics

    times = sorted(candidates)
    if len(times) > MAX_EVENTS:  # gleichmäßig über das Video verteilt
        times = [times[int(i)] for i in np.linspace(0, len(times) - 1, MAX_EVENTS)]
    size = geometry.scene_size
    grid = _grid(size)
    base_mask = scene_mask([defaults["minimap"], defaults["killfeed"], defaults["weapon"], defaults["ammo"]], size)
    maps: list[np.ndarray] = []
    # Overlay-Statistik aus Bildpaaren mit Kameradrehung: Anteil "unverändert" und Struktur pro Pixel
    unchanged_sum = np.zeros((size[1], size[0]), np.float32)
    texture_sum = np.zeros((size[1], size[0]), np.float32)
    static_pairs = [0]
    rule_camera = Camera(size[0], size[1], rule_hfov)
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    votes: list[tuple[int, int, int, int]] = []
    search_size = [0, 0]

    def make(pts: float, frame: np.ndarray) -> Sample:
        content = geometry.crop(frame)
        gray = cv2.cvtColor(content, cv2.COLOR_BGR2GRAY)
        search = crop_roi(content, SEARCH_ROI)
        if search.shape[0] > SEARCH_MAX_HEIGHT:
            scale = SEARCH_MAX_HEIGHT / search.shape[0]
            search = cv2.resize(search, (max(1, int(search.shape[1] * scale)), SEARCH_MAX_HEIGHT),
                                interpolation=cv2.INTER_AREA)
        search_size[:] = [search.shape[1], search.shape[0]]
        return Sample(pts=pts, scene=cv2.resize(gray, size, interpolation=cv2.INTER_AREA), extra={"search": search})

    def on_window(_: int, t: float, samples: list[Sample]) -> None:
        m = spike_map(t, samples, grid)
        if m is not None:
            maps.append(m)
        pre = [s for s in samples if t - PRE_WINDOW <= s.pts <= t - GUARD]
        post = [s for s in samples if t + 0.12 <= s.pts <= t + POST_WINDOW]
        if pre:
            # Für das Sichtfeld mehrere Bildpaare im Fenster: Ist der Ton versetzt, liegt die Drehung
            # (z.B. ein Flick) nicht direkt vor dem Geräusch.
            for end in pre[::-2][:3]:
                start = _partner(pre, end)
                if start is None:
                    continue
                tracked = track_points(start.scene, end.scene, base_mask)
                if tracked is None:
                    continue
                pairs.append(tracked)
                # Overlay-Erkennung nur aus Bildpaaren, in denen sich die Kamera DREHT: Dann ändert sich
                # jeder strukturierte Weltpunkt von Frame zu Frame (egal wie weit weg), Arm/Waffe/HUD
                # nicht. Steht die Kamera, sähe sonst die ganze Welt "statisch" aus – übrig blieben
                # bewegte Range-Bots, deren Bewegung wie eigene Bewegung wirkte.
                a, b = tracked
                rotation, _ = robust_rotation(rule_camera.bearings(a), rule_camera.bearings(b))
                predicted = rule_camera.project(rule_camera.bearings(a) @ rotation.T)
                if np.median(np.linalg.norm(predicted - a, axis=1)) >= STATIC_CAMERA_FLOW:
                    diff = np.abs(end.scene.astype(np.int16) - start.scene.astype(np.int16))
                    np.add(unchanged_sum, diff <= STATIC_TOLERANCE, out=unchanged_sum)
                    np.add(texture_sum, _texture(end.scene), out=texture_sum)
                    static_pairs[0] += 1
        if pre and post:
            # Frühestes Frame vor und eines deutlich nach dem Geräusch: so fällt der Schuss auch dann
            # dazwischen, wenn Ton und Bild der Aufnahme um bis zu ~0,2 s versetzt sind.
            before = read_numbers(pre[0].extra["search"], search=True)
            after = read_numbers(post[len(post) // 2].extra["search"], search=True)
            for rb in before:
                for ra in after:
                    if _iou(rb.box, ra.box) >= 0.3 and 1 <= rb.value - ra.value <= MAX_SHOTS_PER_STEP:
                        votes.append(rb.box)

    walk_windows(info, times, make, on_window, interval=1 / 30, progress=progress)
    diagnostics["events"] = len(maps)

    if len(maps) >= MIN_EVENTS:
        heat = np.percentile(np.stack(maps), HEAT_PERCENTILE, axis=0)
        diagnostics["heat"] = heat
        weapon, score = weapon_from_heat(heat)
        if weapon is not None:
            setup.weapon_roi, setup.sources["weapon"] = weapon, "auto"
            diagnostics["weapon_score"] = round(score, 2)

    ammo, n_votes = ammo_from_votes(votes, tuple(search_size))
    diagnostics["ammo_votes"] = n_votes
    if ammo is not None:
        setup.ammo_roi, setup.sources["ammo"] = ammo, "auto"

    if settings.auto_fov:
        estimate = estimate_hfov(pairs, size)
        diagnostics["hfov_estimate"] = estimate
        if estimate is not None:  # Die Schätzung aus diesem Video geht einer älteren Kalibrierung vor
            if abs(estimate - rule_hfov) > FOV_MISMATCH:
                setup.hfov_deg, setup.sources["hfov"] = estimate, "video"
            else:
                setup.hfov_deg, setup.sources["hfov"] = rule_hfov, "valorant"

    if static_pairs[0] >= MIN_STATIC_FRAMES:
        # "Meistens unverändert" statt "nie verändert": Waffe und Arm zucken bei Schüssen und wippen
        # beim Laufen, stehen aber die meiste Zeit an derselben Stelle. Nur strukturierte Stellen
        # zählen: Einfarbige Flächen sehen immer gleich aus, liefern aber keine Verfolgungspunkte.
        unchanged = unchanged_sum / static_pairs[0]
        textured = texture_sum / static_pairs[0] > STATIC_TEXTURE
        static = cv2.dilate(((unchanged >= STATIC_SHARE) & textured).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        fraction = float(static[base_mask > 0].mean()) if (base_mask > 0).any() else 0.0
        diagnostics["static_fraction"] = round(fraction, 3)
        if 0 < fraction <= MAX_STATIC_FRACTION:  # mehr wäre eher eine ruhige Szene als ein Overlay
            setup.static_mask = static
            setup.sources["static_overlay"] = "auto"
    return setup, diagnostics
