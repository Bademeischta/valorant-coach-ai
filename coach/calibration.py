"""Kalibrierung der Schussanalyse mit eigenen Range-Aufnahmen.

Du nimmst in der Range kurze Clips auf, in denen du jeweils nur eine Sache machst
(stehend schießen, im Laufen schießen, Counter-Strafe, Flick). Weil das Etikett jedes
Clips bekannt ist, lassen sich daraus die Schwellen ablesen, die deine Aufnahme-
Einstellungen (Auflösung, HUD, Bildrate) am besten trennen – und man sieht, wie
zuverlässig die Messung bei dir ist.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from coach.config import Settings
from coach.video.audio import analyze_audio
from coach.video.frames import extract_frame
from coach.video.probe import probe_video
from coach.video.shots import (
    BOTTOM_HUD_ROI,
    CROSSHAIR_ROI,
    Thresholds,
    analyze_shots,
    classify_movement,
    scene_mask,
)

LABELS: dict[str, str] = {
    "still": "Stehend geschossen",
    "moving": "Im Laufen geschossen",
    "counter_strafe": "Counter-Strafe",
    "flick": "Flick, dann Schuss",
}
MIN_SHOTS = 5
MIN_ACCURACY = 0.75


class CalibrationError(ValueError):
    """Kalibrierung nicht möglich (Text ist für Nutzer gedacht)."""


@dataclass
class ClipFeatures:
    label: str
    video: Path
    shots: list[dict] = field(default_factory=list)
    quiet: list[dict] = field(default_factory=list)


def quiet_times(onsets: list[float], duration: float, count: int, gap: float = 0.5) -> list[float]:
    """Zeitpunkte ohne Geräusch in der Nähe – Gegenbeispiele für die Eigen-Schuss-Erkennung."""
    grid = np.arange(0.5, max(0.5, duration - 0.5), 0.1)
    onset_arr = np.asarray(onsets) if onsets else np.asarray([-99.0])
    free = [float(t) for t in grid if np.min(np.abs(onset_arr - t)) >= gap]
    if len(free) <= count:
        return free
    return [free[int(i)] for i in np.linspace(0, len(free) - 1, count)]


def collect_clip(path: Path, label: str, settings: Settings) -> ClipFeatures:
    if label not in LABELS:
        raise CalibrationError(f"Unbekanntes Etikett: {label}")
    info = probe_video(path)
    if not info.has_audio:
        raise CalibrationError(f"{path.name}: Die Aufnahme hat keine Tonspur – Spielsound mit aufnehmen.")
    onsets = analyze_audio(path).onsets
    if not onsets:
        raise CalibrationError(f"{path.name}: Keine Schussgeräusche gefunden.")
    quiet = quiet_times(onsets, info.duration, count=min(60, max(10, len(onsets))))
    events = analyze_shots(
        info, onsets + quiet,
        weapon_roi=settings.weapon_roi, ammo_roi=settings.ammo_roi,
        minimap_roi=settings.minimap_roi, killfeed_roi=settings.killfeed_roi,
        hfov_deg=settings.hfov_deg,
    )
    return ClipFeatures(label, path, events[: len(onsets)], events[len(onsets) :])


def best_split(positive: list[float], negative: list[float]) -> tuple[float, float]:
    """Schwelle t (positiv ≥ t, negativ < t) mit der höchsten Balanced Accuracy."""
    if not positive or not negative:
        raise CalibrationError("Für eine Schwelle braucht es Beispiele beider Klassen.")
    pos, neg = np.asarray(positive, float), np.asarray(negative, float)
    values = np.unique(np.concatenate([pos, neg]))
    candidates = np.concatenate([[values[0] - 1e-6], (values[:-1] + values[1:]) / 2, [values[-1] + 1e-6]])
    best_t, best_acc = float(candidates[0]), -1.0
    for t in candidates:
        acc = 0.5 * (np.mean(pos >= t) + np.mean(neg < t))
        # Bei Gleichstand die Schwelle in der Mitte der Lücke bevorzugen (stabiler)
        if acc > best_acc + 1e-9:
            best_t, best_acc = float(t), float(acc)
    return best_t, best_acc


def band(positive: list[float], negative: list[float]) -> tuple[float, float, float]:
    """(still_schwelle, bewegt_schwelle, genauigkeit). Werte dazwischen gelten als unklar.

    Die Range-Clips zeigen die Extreme (voll gelaufen vs. gestoppt). Im Match kommt viel
    dazwischen vor – Gehen, Abbremsen –, und auch das macht ungenau. Deshalb liegen die
    Schwellen nah an den Steh-Werten statt in der Mitte der Lücke.
    """
    split, acc = best_split(positive, negative)
    lo = float(np.percentile(negative, 95))
    hi = float(np.percentile(positive, 10))
    if hi <= lo:  # Klassen überlappen: eine einzige Schwelle, keine Unklar-Zone
        return split, split, acc
    still_t = lo * 1.25 if lo > 0 else 0.25 * hi
    moving_t = min(hi, max(still_t * 1.5, lo + 0.2 * (hi - lo)))
    return min(still_t, moving_t), moving_t, acc


def _values(events: list[dict], key: str) -> list[float]:
    return [float(e[key]) for e in events if e.get(key) is not None]


def calibrate(clips: dict[str, list[Path]], settings: Settings) -> dict:
    if not clips.get("still") or not clips.get("moving"):
        raise CalibrationError("Mindestens je ein Clip 'stehend' (--still) und 'im Laufen' (--moving) wird gebraucht.")
    features = [collect_clip(Path(p), label, settings) for label, paths in clips.items() for p in paths]
    by_label: dict[str, list[dict]] = {label: [] for label in LABELS}
    for f in features:
        by_label[f.label].extend(f.shots)
    for label, shots in by_label.items():
        if clips.get(label) and len(shots) < MIN_SHOTS:
            raise CalibrationError(f"Zu wenige Schüsse für '{LABELS[label]}' ({len(shots)}, mindestens {MIN_SHOTS}).")

    defaults = Thresholds()
    warnings: list[str] = []

    # 1) Eigener Schuss: Sprung im Waffen-/Munitionsbereich bei Schüssen vs. ruhige Momente
    all_shots = [e for f in features for e in f.shots]
    all_quiet = [e for f in features for e in f.quiet]
    own_thr, own_acc = best_split(_values(all_shots, "own_score"), _values(all_quiet, "own_score"))
    own_thr = max(own_thr, 1.2)
    if own_acc < MIN_ACCURACY:
        warnings.append("Eigene Schüsse lassen sich kaum erkennen – prüfe mit `hud-check`, ob Waffen- und Munitionsbereich passen.")

    # 2) Bewegung: Parallaxe-Rest im Laufen vs. stehend/Counter-Strafe/Flick
    moving_shots = by_label["moving"]
    still_shots = by_label["still"] + by_label["counter_strafe"] + by_label["flick"]
    trans_pos, trans_neg = _values(moving_shots, "translation_dps"), _values(still_shots, "translation_dps")
    if len(trans_pos) < 3 or len(trans_neg) < 3:
        raise CalibrationError("Zu wenige messbare Schüsse für die Bewegungserkennung – Szene mit mehr Struktur wählen (nicht gegen eine leere Wand).")
    still_t, moving_t, trans_acc = band(trans_pos, trans_neg)
    if trans_acc < MIN_ACCURACY:
        warnings.append("Laufen und Stehen lassen sich über die Bildbewegung nicht zuverlässig trennen.")

    # 3) Wippen der Waffe: nur verwenden, wenn es wirklich trennt
    bob_pos, bob_neg = _values(moving_shots, "viewmodel"), _values(still_shots, "viewmodel")
    bob_still = bob_moving = None
    bob_acc = None
    if len(bob_pos) >= 3 and len(bob_neg) >= 3:
        b_still, b_moving, bob_acc = band(bob_pos, bob_neg)
        if bob_acc >= 0.85:
            bob_still, bob_moving = b_still, b_moving

    # 4) Flick: Kameradrehung bei Flick-Schüssen vs. ruhigen Schüssen
    flick_t, flick_acc = defaults.flick_dps, None
    if by_label["flick"]:
        rot_neg = _values(by_label["still"] + by_label["counter_strafe"], "rotation_dps")
        rot_pos = _values(by_label["flick"], "rotation_dps")
        if rot_pos and rot_neg:
            flick_t, flick_acc = best_split(rot_pos, rot_neg)
            flick_t = max(flick_t, 30.0)

    thresholds = Thresholds(
        moving_translation_dps=round(moving_t, 2),
        still_translation_dps=round(min(still_t, moving_t), 2),
        moving_bob=None if bob_moving is None else round(bob_moving, 4),
        still_bob=None if bob_still is None else round(bob_still, 4),
        own_shot_score=round(own_thr, 2),
        flick_dps=round(flick_t, 1),
    )

    # Ergebnis mit den neuen Schwellen pro Clip-Art nachrechnen
    per_label = {}
    for label, shots in by_label.items():
        if not shots:
            continue
        own = [e for e in shots if e.get("own_score") is not None and e["own_score"] >= thresholds.own_shot_score]
        states = [classify_movement(e.get("translation_dps"), e.get("viewmodel"), thresholds) for e in shots]
        expected = "moving" if label == "moving" else "still"
        known = [s for s in states if s != "unclear"]
        per_label[label] = {
            "shots": len(shots),
            "own_detected": round(len(own) / len(shots), 3),
            "moving": states.count("moving"),
            "still": states.count("still"),
            "unclear": states.count("unclear"),
            "correct": round(sum(1 for s in known if s == expected) / len(known), 3) if known else None,
        }

    return {
        "version": 1,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "thresholds": thresholds.to_dict(),
        "report": {
            "own_shot": {"threshold": thresholds.own_shot_score, "accuracy": round(own_acc, 3)},
            "translation": {"still": thresholds.still_translation_dps, "moving": thresholds.moving_translation_dps,
                            "accuracy": round(trans_acc, 3)},
            "viewmodel": {"used": bob_moving is not None, "accuracy": None if bob_acc is None else round(bob_acc, 3)},
            "flick": {"threshold": thresholds.flick_dps, "accuracy": None if flick_acc is None else round(flick_acc, 3)},
            "per_label": per_label,
            "warnings": warnings,
        },
        "clips": [{"video": f.video.name, "label": f.label, "shots": len(f.shots)} for f in features],
    }


def save_calibration(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp") as f:
            tmp = Path(f.name)
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.0f} %"


def format_report(result: dict) -> str:
    rep, thr = result["report"], result["thresholds"]
    lines = [
        "Kalibrierung abgeschlossen",
        "",
        f"Eigene Schüsse erkennen:  Schwelle {thr['own_shot_score']:.2f}  · Genauigkeit {_pct(rep['own_shot']['accuracy'])}",
        f"Laufen vs. Stehen:        still ≤ {thr['still_translation_dps']:.1f} °/s, bewegt ≥ {thr['moving_translation_dps']:.1f} °/s"
        f"  · Genauigkeit {_pct(rep['translation']['accuracy'])}",
        f"Waffen-Wippen:            {'wird genutzt' if rep['viewmodel']['used'] else 'nicht genutzt'}"
        f"  · Genauigkeit {_pct(rep['viewmodel']['accuracy'])}",
        f"Flick-Erkennung:          ab {thr['flick_dps']:.0f} °/s  · Genauigkeit {_pct(rep['flick']['accuracy'])}",
        "",
        f"{'Clip-Art':<22}{'Schüsse':>8}{'eigen erkannt':>15}{'bewegt':>8}{'still':>7}{'unklar':>8}{'richtig':>9}",
    ]
    for label, row in rep["per_label"].items():
        lines.append(
            f"{LABELS[label]:<22}{row['shots']:>8}{_pct(row['own_detected']):>15}{row['moving']:>8}"
            f"{row['still']:>7}{row['unclear']:>8}{_pct(row['correct']):>9}"
        )
    if rep["warnings"]:
        lines += ["", "Hinweise:"] + [f"- {w}" for w in rep["warnings"]]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# HUD-Check: Zeigt, welche Bildbereiche die Analyse verwendet
# ---------------------------------------------------------------------------
def hud_check(video: Path, t: float, settings: Settings, out: Path) -> Path:
    img = extract_frame(video, t)
    h, w = img.shape[:2]
    mask = cv2.resize(scene_mask([settings.minimap_roi, settings.killfeed_roi, settings.weapon_roi, settings.ammo_roi]),
                      (w, h), interpolation=cv2.INTER_NEAREST)
    tint = img.copy()
    tint[mask > 0] = (0.6 * tint[mask > 0] + 0.4 * np.array([60, 200, 60])).astype(np.uint8)
    boxes = [
        ("Minimap", settings.minimap_roi, (255, 160, 60)),
        ("Killfeed", settings.killfeed_roi, (60, 160, 255)),
        ("Waffe", settings.weapon_roi, (60, 60, 255)),
        ("Munition", settings.ammo_roi, (40, 220, 255)),
        ("Fadenkreuz (ignoriert)", CROSSHAIR_ROI, (200, 200, 200)),
        ("HUD unten (ignoriert)", BOTTOM_HUD_ROI, (150, 150, 150)),
    ]
    for name, roi, color in boxes:
        x0, y0, x1, y1 = roi
        p0, p1 = (int(x0 * w), int(y0 * h)), (int(x1 * w) - 1, int(y1 * h) - 1)
        cv2.rectangle(tint, p0, p1, color, max(2, w // 640))
        cv2.putText(tint, name, (p0[0] + 6, p0[1] + int(22 * w / 1280) + 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * w / 1280, color, max(1, w // 960), cv2.LINE_AA)
    cv2.putText(tint, "Gruen = Bereich fuer die Bewegungsmessung", (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX,
                0.6 * w / 1280, (60, 230, 60), max(1, w // 960), cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), tint, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out
