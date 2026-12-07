"""Kalibrierung und Prüfung der Schussanalyse mit eigenen Range-Aufnahmen.

1. **Kalibrieren:** Kurze Range-Clips mit bekanntem Etikett (stehend, laufend, Counter-Strafe,
   Flick). Daraus werden die Schwellen bestimmt. Die Kalibrierung wird nur aktiv, wenn sie eine
   Qualitätsprüfung besteht – sonst wird sie gespeichert, aber nicht verwendet.
2. **Prüfen:** Neue, separate Aufnahmen (andere Dateien) werden mit den Schwellen ausgewertet.
   Erst wenn diese Prüfung besteht, erscheinen im Report Coaching-Urteile. Vorher sind alle
   Zahlen ausdrücklich experimentell.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable

import numpy as np

from coach.config import Settings
from coach.video.audio import analyze_audio
from coach.video.hud_detect import prepare_setup
from coach.video.frames import extract_frame
from coach.video.hud_overlay import read_ammo_at, save_hud_overlay
from coach.video.probe import probe_video
from coach.video.shots import (
    ASPECT_TOLERANCE,
    CALIBRATION_VERSION,
    Thresholds,
    body_motion,
    analyze_shots,
    classify_movement,
    load_calibration,
    mark_follow_ups,
)

LABELS: dict[str, str] = {
    "still": "Stehend geschossen",
    "moving": "Im Laufen geschossen",
    "counter_strafe": "Counter-Strafe",
    "flick": "Flick, dann Schuss",
}
MIN_SHOTS = 5             # darunter ist keine Auswertung möglich
# Qualitätsgrenze: so gut muss es sein, damit Schwellen bzw. Urteile verwendet werden
MIN_SEPARATION = 0.90     # Trennschärfe Laufen vs. Stehen (Balanced Accuracy)
MIN_CORRECT = 0.85        # Anteil richtig eingeordneter Schüsse pro Clip-Art
MIN_CONFIRMED = 0.85      # Anteil der Schüsse, die über die Munition bestätigt wurden
MAX_UNCLEAR = 0.30        # höchstens so viele "unklar" pro Clip-Art
# Messrauschen bei echten Aufnahmen: Stehende und Flick-Schüsse lagen nie über ~2,3 °/s. Engere
# Schwellen aus einem ruhigen Range-Clip wären in Matches (Rauch, Effekte, Gegner) zu empfindlich.
MIN_STILL_DPS = 2.5
MIN_MOVING_DPS = 3.5
# Diese Clip-Arten lassen sich zuverlässig ausführen und prüfen die Messung. Counter-Strafe ist die
# Fähigkeit, die gemessen wird – dort ist "sauber gestoppt" nicht garantiert, also ein Ergebnis.
GATED = ("still", "moving", "flick")
MIN_MEASURED = 8          # mindestens so viele gemessene Schüsse pro Clip-Art


class CalibrationError(ValueError):
    """Kalibrierung nicht möglich (Text ist für Nutzer gedacht)."""


@dataclass
class ClipFeatures:
    label: str
    video: Path
    fingerprint: str
    shots: list[dict] = field(default_factory=list)
    hfov: float | None = None
    aspect: float | None = None
    ammo: dict = field(default_factory=dict)  # Diagnose: Lesbarkeit, Kugeln laut Munition, Ton-Versatz
    hfov_estimate: float | None = None        # Schätzung aus dem Video (nur zur Kontrolle)
    static_fraction: float | None = None      # ausgeblendeter Anteil (Arm, Waffe, HUD), falls angewendet


def fingerprint(path: Path) -> str:
    """Inhalts-Prüfsumme – erkennt denselben Clip auch unter anderem Namen."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_duplicates(todo: list[tuple[str, Path]], known: dict[str, str] | None = None) -> dict[Path, str]:
    prints: dict[Path, str] = {}
    seen: dict[str, tuple[str, Path]] = {}
    for label, path in todo:
        fp = fingerprint(path)
        if fp in seen:
            other_label, other_path = seen[fp]
            raise CalibrationError(
                f"Derselbe Clip wurde mehrfach eingereicht ({other_path.name} als „{LABELS.get(other_label, other_label)}“ "
                f"und {path.name} als „{LABELS.get(label, label)}“). Jede Clip-Art braucht eine eigene Aufnahme."
            )
        if known and fp in known:
            raise CalibrationError(
                f"{path.name} wurde schon zum Kalibrieren verwendet. Für die Prüfung braucht es neue, separate Aufnahmen."
            )
        seen[fp] = (label, path)
        prints[path] = fp
    return prints


def collect_clip(path: Path, label: str, settings: Settings, fp: str = "") -> ClipFeatures:
    if label not in LABELS:
        raise CalibrationError(f"Unbekanntes Etikett: {label}")
    info = probe_video(path)
    if not info.has_audio:
        raise CalibrationError(f"{path.name}: Die Aufnahme hat keine Tonspur – Spielsound mit aufnehmen.")
    onsets = analyze_audio(path).onsets
    if not onsets:
        raise CalibrationError(f"{path.name}: Keine Schussgeräusche gefunden.")
    setup, diagnostics = prepare_setup(info, onsets, settings)
    analysis = analyze_shots(info, onsets, setup, own_mode=settings.own_shot_mode)
    mark_follow_ups(analysis.events)
    shot_steps = [s for s in analysis.steps if s.kind == "shot"]
    ammo = {
        "sounds": len(analysis.events),
        "bullets": sum(s.old - s.new for s in shot_steps),          # laut Munitionsanzeige abgegeben
        "matched": sum(1 for e in analysis.events if e.get("own")),  # davon einem Geräusch zugeordnet
        "readable": round(analysis.readable_ratio, 3),
        "reloads": sum(1 for s in analysis.steps if s.kind == "reload"),
        "source": setup.sources.get("ammo"),
        "votes": diagnostics.get("ammo_votes"),
        "av_offset_ms": round(analysis.av_offset * 1000),
    }
    return ClipFeatures(label, path, fp, analysis.events, setup.hfov_deg, setup.geometry.aspect, ammo,
                        diagnostics.get("hfov_estimate"),
                        diagnostics.get("static_fraction") if setup.static_mask is not None else None)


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


LEAK_GRID = np.arange(0.0, 0.0601, 0.0025)  # geprüfte Drehanteile (0–6 % der Drehgeschwindigkeit)


def fit_rotation_leak(moving: list[dict], still: list[dict]) -> tuple[float, tuple[float, float, float]]:
    """Drehanteil, der Laufen und Nicht-Laufen am besten trennt, und das zugehörige Schwellenband.

    Kleine Sichtfeld- oder Verfolgungsfehler erzeugen bei schnellen Flicks scheinbare Parallaxe,
    proportional zur Drehgeschwindigkeit. Ein größerer Anteil wird nur genommen, wenn er die Trennung
    wirklich verbessert (sonst bleibt es beim kleineren).
    """
    best: tuple[float, tuple[float, float, float]] | None = None
    for k in LEAK_GRID:
        thr = Thresholds(rotation_leak=float(k))
        pos = [v for e in moving if (v := body_motion(e.get("translation_dps"), e.get("rotation_dps"), thr)) is not None]
        neg = [v for e in still if (v := body_motion(e.get("translation_dps"), e.get("rotation_dps"), thr)) is not None]
        result = band(pos, neg)
        if best is None or result[2] > best[1][2] + 0.005:
            best = (round(float(k), 4), result)
    assert best is not None
    return best


def _values(events: list[dict], key: str) -> list[float]:
    return [float(e[key]) for e in events if e.get(key) is not None]


def _ammo_totals(features: list[ClipFeatures]) -> dict[str, dict]:
    """Munitions-Diagnose pro Clip-Art (über alle Clips der Art summiert)."""
    totals: dict[str, dict] = {}
    for f in features:
        t = totals.setdefault(f.label, {"sounds": 0, "bullets": 0, "matched": 0, "readable_sum": 0.0})
        a = f.ammo or {}
        t["sounds"] += a.get("sounds", len(f.shots))
        t["bullets"] += a.get("bullets", 0)
        t["matched"] += a.get("matched", 0)
        t["readable_sum"] += a.get("readable", 0.0) * a.get("sounds", len(f.shots))
    for t in totals.values():
        t["readable"] = t.pop("readable_sum") / t["sounds"] if t["sounds"] else 0.0
    return totals


def _evaluate(by_label: dict[str, list[dict]], thresholds: Thresholds, own_mode: str,
              ammo: dict[str, dict] | None = None) -> tuple[dict, list[str]]:
    """Ergebnis pro Clip-Art mit gegebenen Schwellen und Liste der nicht erfüllten Qualitätsgrenzen.

    Die Munitions-Quote bezieht sich auf die Kugeln, die laut Anzeige abgegeben wurden – nicht auf
    alle Geräusche. In echten Clips gibt es viele andere Knalle (Treffer, Bots, Nachladen, Schritte).
    """
    per_label, failures = {}, []
    ammo = ammo or {}
    for label, shots in by_label.items():
        if not shots:
            continue
        confirmed = [e for e in shots if e.get("own")] if own_mode != "spike" else list(shots)
        # Bewertet wird nur der erste Schuss einer Salve (siehe mark_follow_ups)
        firsts = [e for e in confirmed if not e.get("follow_up")]
        states = [classify_movement(e.get("translation_dps"), e.get("viewmodel"), thresholds, e.get("rotation_dps"))
                  for e in firsts]
        expected = "moving" if label == "moving" else "still"
        known = [s for s in states if s != "unclear"]
        totals = ammo.get(label, {})
        bullets = totals.get("bullets", 0)
        row = {
            "sounds": len(shots),
            "bullets": bullets,
            "shots": len(confirmed),
            "first_shots": len(firsts),
            "own_detected": round(min(1.0, len(confirmed) / bullets), 3) if bullets else None,
            "readable": round(totals["readable"], 3) if "readable" in totals else None,
            "moving": states.count("moving"),
            "still": states.count("still"),
            "unclear": states.count("unclear"),
            "correct": round(sum(1 for s in known if s == expected) / len(known), 3) if known else None,
        }
        per_label[label] = row
        name = LABELS[label]
        if label not in GATED:
            row["skill"] = True  # Ergebnis deiner Ausführung, keine Qualitätsgrenze
            continue
        if own_mode != "spike":
            if not bullets and (row["readable"] or 0) < 0.5:
                failures.append(f"{name}: Munitionsanzeige nicht gelesen (nur {row['readable'] or 0:.0%} der Geräusche) "
                                "– Clip mit `hud-check` prüfen")
            elif not bullets:
                failures.append(f"{name}: Munition sinkt nicht – in der Range „Unendliche Munition“ ausschalten")
            elif row["own_detected"] < MIN_CONFIRMED:
                failures.append(f"{name}: nur {row['own_detected']:.1%} der abgegebenen Kugeln ({bullets}) einem "
                                "Schussgeräusch zugeordnet")
        if len(known) < MIN_MEASURED:
            failures.append(f"{name}: nur {len(known)} messbare Einzelschüsse bzw. erste Schüsse einer Salve "
                            f"(mindestens {MIN_MEASURED}) – mehr einzelne Schüsse mit kurzer Pause abgeben")
        if row["correct"] is not None and row["correct"] < MIN_CORRECT:
            failures.append(f"{name}: nur {row['correct']:.1%} richtig eingeordnet (nötig {MIN_CORRECT:.0%})")
        if states and row["unclear"] / len(states) > MAX_UNCLEAR:
            failures.append(f"{name}: {row['unclear']} von {len(states)} Schüssen unklar")
    return per_label, failures


def _collect(clips: dict[str, list[Path]], settings: Settings, progress, known: dict | None = None):
    todo = [(label, Path(p)) for label, paths in clips.items() for p in paths]
    prints = _check_duplicates(todo, known)
    features = []
    for i, (label, path) in enumerate(todo):
        if progress:
            progress(0.05 + 0.9 * i / len(todo), f"Werte Clip {i + 1}/{len(todo)} aus ({LABELS.get(label, label)}) …")
        features.append(collect_clip(path, label, settings, prints[path]))
    by_label: dict[str, list[dict]] = {label: [] for label in LABELS}
    for f in features:
        by_label[f.label].extend(f.shots)
    for label, shots in by_label.items():
        if clips.get(label) and len(shots) < MIN_SHOTS:
            raise CalibrationError(f"Zu wenige Schüsse für „{LABELS[label]}“ ({len(shots)}, mindestens {MIN_SHOTS}).")
    return features, by_label


def calibrate(
    clips: dict[str, list[Path]],
    settings: Settings,
    progress: Callable[[float, str], None] | None = None,
) -> dict:
    if not clips.get("still") or not clips.get("moving"):
        raise CalibrationError("Mindestens je ein Clip „stehend“ (--still) und „im Laufen“ (--moving) wird gebraucht.")
    features, by_label = _collect(clips, settings, progress)
    own_mode = settings.own_shot_mode
    # Schwellen nur aus ersten Schüssen: Folgeschüsse sind vom Rückstoß verfälscht und oft schon
    # wieder in Bewegung – ihre Clip-Bezeichnung stimmt nicht sicher.
    usable = {label: [e for e in shots if (e.get("own") or own_mode == "spike") and not e.get("follow_up")]
              for label, shots in by_label.items()}

    # Bewegung: Parallaxe-Rest im Laufen vs. stehend/Flick (nur bestätigte erste Schüsse). Counter-
    # Strafe-Schüsse sind nicht sicher "stehend" – viele schießen, bevor sie ganz gestoppt haben.
    moving_shots = usable["moving"]
    still_shots = usable["still"] + usable["flick"]
    trans_pos, trans_neg = _values(moving_shots, "translation_dps"), _values(still_shots, "translation_dps")
    if len(trans_pos) < 3 or len(trans_neg) < 3:
        raise CalibrationError(
            "Zu wenige messbare, bestätigte Schüsse für die Bewegungserkennung. Prüfe mit `hud-check`, ob die "
            "Munitionsanzeige gelesen wird, und nimm eine Szene mit Struktur auf (keine leere Wand)."
        )
    leak, (still_t, moving_t, separation) = fit_rotation_leak(moving_shots, still_shots)
    still_t, moving_t = max(min(still_t, moving_t), MIN_STILL_DPS), max(moving_t, MIN_MOVING_DPS)

    # Wippen der Waffe: nur verwenden, wenn es wirklich trennt
    bob_pos, bob_neg = _values(moving_shots, "viewmodel"), _values(still_shots, "viewmodel")
    bob_still = bob_moving = bob_acc = None
    if len(bob_pos) >= 3 and len(bob_neg) >= 3:
        b_still, b_moving, bob_acc = band(bob_pos, bob_neg)
        if bob_acc >= 0.9:
            bob_still, bob_moving = b_still, b_moving

    # Flick: Kameradrehung bei Flick-Schüssen vs. ruhigen Schüssen
    flick_t, flick_acc = Thresholds().flick_dps, None
    rot_pos = _values(usable["flick"], "rotation_dps")
    rot_neg = _values(usable["still"], "rotation_dps")
    if rot_pos and rot_neg:
        flick_t, flick_acc = best_split(rot_pos, rot_neg)
        flick_t = max(flick_t, 30.0)

    thresholds = Thresholds(
        moving_translation_dps=round(moving_t, 2),
        still_translation_dps=round(still_t, 2),
        moving_bob=None if bob_moving is None else round(bob_moving, 4),
        still_bob=None if bob_still is None else round(bob_still, 4),
        flick_dps=round(flick_t, 1),
        rotation_leak=leak,
    )
    per_label, failures = _evaluate(by_label, thresholds, own_mode, _ammo_totals(features))
    if separation < MIN_SEPARATION:
        failures.insert(0, f"Laufen und Stehen lassen sich nicht sicher trennen (Trennschärfe {separation:.1%}, "
                           f"nötig {MIN_SEPARATION:.0%})")
    aspect = _aspect(features)
    if aspect is None:
        failures.append("Die Clips haben unterschiedliche Seitenverhältnisse – alle im selben Format aufnehmen "
                        "wie deine Matches")
    hfovs = [f.hfov for f in features if f.hfov is not None]
    return {
        "version": CALIBRATION_VERSION,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "passed": not failures,
        "failures": failures,
        "thresholds": thresholds.to_dict(),
        "hfov_deg": round(float(np.median(hfovs)), 1) if hfovs else None,
        "aspect": None if aspect is None else round(aspect, 3),
        "own_mode": own_mode,
        "report": {
            "translation": {"still": thresholds.still_translation_dps, "moving": thresholds.moving_translation_dps,
                            "accuracy": round(separation, 3), "rotation_leak": leak},
            "viewmodel": {"used": bob_moving is not None, "accuracy": None if bob_acc is None else round(bob_acc, 3)},
            "flick": {"threshold": thresholds.flick_dps, "accuracy": None if flick_acc is None else round(flick_acc, 3)},
            "per_label": per_label,
        },
        "clips": [_clip_info(f) for f in features],
        "validation": None,
    }


def validate(
    clips: dict[str, list[Path]],
    settings: Settings,
    progress: Callable[[float, str], None] | None = None,
) -> dict:
    """Prüft die aktive Kalibrierung an neuen, separaten Aufnahmen und speichert das Ergebnis."""
    path = settings.calibration_path
    state = load_calibration(path)
    if not state.calibrated:
        raise CalibrationError(f"Keine bestandene Kalibrierung vorhanden. {state.reason or ''}".strip())
    if not clips.get("still") or not clips.get("moving"):
        raise CalibrationError("Für die Prüfung braucht es mindestens je einen neuen Clip „stehend“ und „im Laufen“.")
    data = json.loads(path.read_text(encoding="utf-8"))
    known = {c["fingerprint"]: c["video"] for c in data.get("clips", []) if c.get("fingerprint")}
    features, by_label = _collect(clips, settings, progress, known=known)
    per_label, failures = _evaluate(by_label, state.thresholds, data.get("own_mode", settings.own_shot_mode),
                                    _ammo_totals(features))
    aspect = _aspect(features)
    if aspect is None or (state.aspect is not None and state.for_aspect(aspect) is not state):
        failures.insert(0, "Die Prüf-Clips haben ein anderes Seitenverhältnis als die Kalibrier-Clips – "
                           "beide im Format deiner Matches aufnehmen")
    validation = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "passed": not failures,
        "failures": failures,
        "per_label": per_label,
        "clips": [_clip_info(f) for f in features],
    }
    data["validation"] = validation
    save_calibration(data, path)
    return validation


def _clip_info(f: ClipFeatures) -> dict:
    return {"video": f.video.name, "label": f.label, "shots": len(f.shots), "fingerprint": f.fingerprint,
            "aspect": None if f.aspect is None else round(f.aspect, 3), "ammo": f.ammo,
            "hfov_estimate": None if f.hfov_estimate is None else round(f.hfov_estimate, 1),
            # Messwerte der bestätigten Schüsse: [Zeit, Parallaxe °/s, Drehung °/s, Waffen-Wippen, Punkte]
            "measurements": [[e["time"], e.get("translation_dps"), e.get("rotation_dps"), e.get("viewmodel"),
                              e.get("tracks")] for e in f.shots if e.get("own")],
            "static_fraction": f.static_fraction}


def _aspect(features: list[ClipFeatures]) -> float | None:
    """Gemeinsames Seitenverhältnis der Clips (None, wenn sie sich unterscheiden)."""
    aspects = [f.aspect for f in features if f.aspect is not None]
    if not aspects:
        return None
    if max(aspects) - min(aspects) > ASPECT_TOLERANCE:
        return None
    return float(np.median(aspects))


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
    # abgerundet: 84,6 % darf nicht als "85 %" neben einer 85-%-Grenze stehen
    return "–" if value is None else f"{int(value * 1000) // 10} %"


def _table(per_label: dict) -> list[str]:
    lines = [f"{'Clip-Art':<22}{'Kugeln':>8}{'gefunden':>10}{'bewegt':>8}{'still':>7}{'unklar':>8}{'richtig':>9}"]
    for label, row in per_label.items():
        correct = "Übung" if row.get("skill") else _pct(row["correct"])
        lines.append(
            f"{LABELS[label]:<22}{row.get('bullets', row['shots']):>8}{_pct(row['own_detected']):>10}{row['moving']:>8}"
            f"{row['still']:>7}{row['unclear']:>8}{correct:>9}"
        )
    if line := skill_line(per_label):
        lines += ["", line]
    lines.append("Kugeln = laut Munitionsanzeige abgegeben, gefunden = davon einem Schussgeräusch zugeordnet")
    return lines


def skill_line(per_label: dict) -> str | None:
    """Ergebnis der Counter-Strafe-Übung in einem Satz (oder None ohne Counter-Strafe-Clip)."""
    row = per_label.get("counter_strafe")
    if not row or not row.get("first_shots"):
        return None
    total = row["still"] + row["moving"] + row["unclear"]
    if not total:
        return None
    return (f"Deine Counter-Strafes: {row['still']} von {total} ersten Schüssen im Stillstand "
            f"({row['still'] / total:.0%}), {row['moving']} noch in Bewegung, {row['unclear']} unklar.")


def _clip_lines(clips: list[dict]) -> list[str]:
    lines = []
    for clip in clips:
        a = clip.get("ammo") or {}
        if not a:
            continue
        offset = a.get("av_offset_ms") or 0
        lines.append(
            f"- {clip['video']} ({LABELS.get(clip['label'], clip['label'])}): Munition lesbar {_pct(a.get('readable'))}, "
            f"{a.get('bullets', 0)} Kugeln, {a.get('matched', 0)} gefunden, {a.get('sounds', 0)} Geräusche, "
            f"Anzeige {'automatisch gefunden' if a.get('source') == 'auto' else 'Standardbereich'}"
            + (f", Ton {offset:+d} ms versetzt (ausgeglichen)" if offset else "")
        )
    return ["", "Pro Clip:", *lines] if lines else []


def format_report(result: dict) -> str:
    rep, thr = result["report"], result["thresholds"]
    status = "BESTANDEN – Schwellen werden verwendet" if result["passed"] else "NICHT BESTANDEN – Schwellen werden NICHT verwendet"
    lines = [
        f"Kalibrierung: {status}",
        "",
        f"Laufen vs. Stehen:  still ≤ {thr['still_translation_dps']:.1f} °/s, bewegt ≥ {thr['moving_translation_dps']:.1f} °/s"
        f"  · Trennschärfe {rep['translation']['accuracy'] * 100:.1f} %",
        f"Waffen-Wippen:      {'wird genutzt' if rep['viewmodel']['used'] else 'nicht genutzt'}",
        f"Flick-Erkennung:    ab {thr['flick_dps']:.0f} °/s",
        f"Drehausgleich:      {thr.get('rotation_leak', 0) * 100:.1f} % der Drehgeschwindigkeit",
        f"Sichtfeld:          {result['hfov_deg']} °" if result.get("hfov_deg") else "Sichtfeld:          –",
        "",
        *_table(rep["per_label"]),
        *_clip_lines(result.get("clips", [])),
    ]
    if result["failures"]:
        lines += ["", "Nicht erfüllt:"] + [f"- {f}" for f in result["failures"]]
    else:
        lines += ["", "Nächster Schritt: mit NEUEN Aufnahmen prüfen (`python -m coach validate …`). "
                      "Erst danach gibt der Report Coaching-Urteile."]
    return "\n".join(lines)


def format_validation(validation: dict) -> str:
    status = "BESTANDEN – Coaching-Urteile sind freigeschaltet" if validation["passed"] else "NICHT BESTANDEN – keine Urteile"
    lines = [f"Prüfung an separaten Aufnahmen: {status}", "", *_table(validation["per_label"]),
             *_clip_lines(validation.get("clips", []))]
    if validation["failures"]:
        lines += ["", "Nicht erfüllt:"] + [f"- {f}" for f in validation["failures"]]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# HUD-Check: Zeigt, welche Bildbereiche die Analyse verwendet
# ---------------------------------------------------------------------------
def hud_check(video: Path, t: float, settings: Settings, out: Path) -> tuple[Path, dict]:
    """Zeichnet Spielbild, erkannte Bereiche, gelesene Munition und Sichtfeld in ein Frame."""
    info = probe_video(video)
    candidates = analyze_audio(video).shot_candidates(settings.max_shot_candidates) if info.has_audio else []
    state = load_calibration(settings.calibration_path)
    setup, diagnostics = prepare_setup(info, candidates, settings, state.hfov_deg)
    path = save_hud_overlay(video, t, settings, out, setup, diagnostics.get("heat"), width=10_000)
    summary = {
        "ammo_value": read_ammo_at(extract_frame(video, t), setup),
        "geometry": setup.geometry.to_dict(),
        "hfov_deg": round(setup.hfov_deg, 1),
        "sources": setup.sources,
        "ammo_votes": diagnostics.get("ammo_votes"),
        "weapon_roi": [round(v, 3) for v in setup.weapon_roi],
        "ammo_roi": [round(v, 3) for v in setup.ammo_roi],
    }
    return path, summary
