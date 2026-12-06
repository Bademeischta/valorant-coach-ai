"""Optionale Referenzsuche und Coaching aus lokalen Messungen."""

from __future__ import annotations

from coach.llm import schemas
from coach.local_model import LocalModel

# Coaching-Heuristiken: ab welchem Anteil Schüsse in Bewegung ein Thema sind.
# Ziel ist so nah wie möglich an 0 %, jeder Schuss in Bewegung streut.
MOVING_RATIO_WEAKNESS = 0.20
MOVING_RATIO_STRENGTH = 0.10
MIN_MEASURED = 8


def find_reference(model: LocalModel, frames: list[bytes]) -> dict | None:
    match = model.predict(frames)
    if match is None:
        return None
    example, distance = match
    return {
        "source": example.source,
        "distance": round(distance, 4),
        "reference": example.analysis.model_dump(),
    }


def _pct(value: float) -> str:
    return f"{value * 100:.0f} %"


def _n(count: int, singular: str, plural: str) -> str:
    return f"{count} {singular if count == 1 else plural}"


def _moments_with(events: list[dict], moments: list[dict], movement: str) -> list[int]:
    hits = set()
    for event in events:
        if event.get("movement") != movement:
            continue
        for m in moments:
            if m["start"] <= event["time"] <= m["end"]:
                hits.add(m["index"])
    return sorted(hits)


COUNTER_STRAFE_DRILLS = [
    schemas.Drill(
        name="Counter-Strafe-Drill",
        where="Range",
        duration_min=10,
        focus="aim_mechanics",
        instructions=(
            "Seitlich mit A/D laufen, Gegentaste kurz antippen und im Stillstand genau einen Schuss auf "
            "Kopfhöhe abgeben, dann weiterlaufen. Erst langsam und sauber, dann schneller. Ziel: Der "
            "Einschlag sitzt jedes Mal genau am Fadenkreuz."
        ),
    ),
    schemas.Drill(
        name="Stopp-dann-Schuss im Deathmatch",
        where="Deathmatch",
        duration_min=15,
        focus="movement",
        instructions=(
            "Ein Deathmatch lang gilt nur eine Regel: Kein Schuss in Bewegung. Peeken, stoppen, schießen, "
            "wieder bewegen. Die Runde aufnehmen und danach erneut messen."
        ),
    ),
]


def summarize(shots: dict, moments: list[dict] | None = None) -> schemas.CoachingReport:
    moments = moments or []
    status = shots["status"]
    status_text = {
        "no_audio": "Die Aufnahme hat keine Tonspur. Ohne Schussgeräusche lassen sich keine Schüsse finden.",
        "no_candidates": "In der Tonspur wurden keine schussähnlichen Geräusche gefunden.",
        "no_own_shots": (
            f"Bei {shots['candidates']} Schussgeräuschen war kein eigener Schuss erkennbar. Wahrscheinlich "
            "passen Waffen- oder Munitionsbereich nicht zu deinem HUD – prüfe das mit "
            "`python -m coach hud-check video.mp4`."
        ),
        "unmeasurable": (
            f"{shots['own_shots']} eigene Schüsse gefunden, aber bei keinem ließ sich die Bewegung davor "
            "sicher messen (zu wenig Struktur im Bild, Rauch, Blitze oder schnelle Schnitte)."
        ),
    }
    if status != "ok":
        return schemas.CoachingReport(
            headline="Lokale Schussanalyse", summary=status_text[status], overall_score=None,
            estimated_level=None, category_scores=[], strengths=[], weaknesses=[], training_plan=[],
            next_match_focus=[], progress_note="",
        )

    ratio = shots["moving_ratio"]
    measured, moving = shots["measured"], shots["moving"]
    parts = [
        f"{shots['own_shots']} eigene Schüsse erkannt, bei {measured} ließ sich die Bewegung davor messen: "
        f"{moving} in Bewegung, {shots['still']} im Stillstand ({_pct(ratio)} in Bewegung).",
    ]
    if shots["unclear"]:
        parts.append(f"{_n(shots['unclear'], 'Schuss war', 'Schüsse waren')} nicht eindeutig.")
    if shots["flicks"]:
        parts.append(f"{_n(shots['flicks'], 'Schuss kam', 'Schüsse kamen')} direkt nach einem Flick – das ist kein Fehler, nur zur Einordnung.")
    if shots["other_sounds"]:
        parts.append(f"{_n(shots['other_sounds'], 'Geräusch stammte', 'Geräusche stammten')} nicht von deiner Waffe (Gegner, Teammates, Utility).")

    strengths: list[schemas.Strength] = []
    weaknesses: list[schemas.Weakness] = []
    drills: list[schemas.Drill] = []
    focus: list[str] = []
    events = shots.get("events", [])

    if not shots["calibrated"]:
        parts.append(
            "Die Schwellen sind noch nicht auf deine Aufnahmen kalibriert, deshalb gibt es hier noch kein Urteil. "
            "Nimm vier kurze Range-Clips auf und führe `python -m coach calibrate` aus (Anleitung im README)."
        )
    elif measured < MIN_MEASURED:
        parts.append(f"Für ein Urteil braucht es mindestens {MIN_MEASURED} gemessene Schüsse.")
    elif ratio >= MOVING_RATIO_WEAKNESS:
        weaknesses.append(schemas.Weakness(
            title="Schüsse in Bewegung",
            detail=f"Bei {moving} von {measured} gemessenen Schüssen hast du dich kurz davor noch bewegt ({_pct(ratio)}).",
            why_it_matters=(
                "In Valorant streuen Waffen in Bewegung extrem. Auch mit perfektem Crosshair Placement gehen "
                "die Kugeln daneben, und du verlierst Duelle, die du eigentlich gewinnst."
            ),
            how_pros_do_it=(
                "Pros stoppen vor jedem Schuss: Gegenrichtung antippen (Counter-Strafe), schießen, weiterbewegen. "
                "In längeren Duellen wechseln sie zwischen Bewegen und Stillstand-Schüssen."
            ),
            fix="Counter-Strafing in der Range drillen und im Deathmatch bewusst nur im Stillstand schießen.",
            category="aim_mechanics",
            priority=1,
            evidence_moments=_moments_with(events, moments, "moving"),
        ))
        drills = list(COUNTER_STRAFE_DRILLS)
        focus = ["Erst stoppen, dann schießen"]
    elif ratio <= MOVING_RATIO_STRENGTH:
        strengths.append(schemas.Strength(
            title="Saubere Stopps vor dem Schuss",
            detail=f"Nur {moving} von {measured} gemessenen Schüssen fielen in Bewegung ({_pct(ratio)}).",
            evidence_moments=_moments_with(events, moments, "still"),
        ))
    else:
        parts.append("Der Anteil liegt im Mittelfeld: meist sauber gestoppt, aber noch nicht konsequent.")
        drills = [COUNTER_STRAFE_DRILLS[0]]
        focus = ["Erst stoppen, dann schießen"]

    headline = f"{_pct(ratio)} deiner Schüsse in Bewegung"
    if not shots["calibrated"]:
        headline += " (unkalibriert)"
    return schemas.CoachingReport(
        headline=headline,
        summary=" ".join(parts),
        overall_score=None,
        estimated_level=None,
        category_scores=[],
        strengths=strengths,
        weaknesses=weaknesses,
        training_plan=drills,
        next_match_focus=focus,
        progress_note="",
    )
