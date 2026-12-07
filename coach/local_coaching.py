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


DIRECTION_TEXT = {"lateral": "seitlich", "forward": "vor/zurück", "diagonal": "diagonal", "vertical": "im Sprung"}


def summarize(shots: dict, moments: list[dict] | None = None, history: list[dict] | None = None) -> schemas.CoachingReport:
    moments = moments or []
    status = shots["status"]
    status_text = {
        "no_audio": "Die Aufnahme hat keine Tonspur. Ohne Schussgeräusche lassen sich keine Schüsse finden.",
        "no_candidates": "In der Tonspur wurden keine schussähnlichen Geräusche gefunden.",
        "no_own_shots": (
            f"Bei {shots['candidates']} Schussgeräuschen ist die Munition nie passend gesunken – kein eigener Schuss "
            "bestätigt. Prüfe mit `python -m coach hud-check video.mp4`, ob die Munitionsanzeige gelesen wird."
        ),
        "ammo_unreadable": (
            f"Die Munitionsanzeige ließ sich bei {shots['candidates']} Schussgeräuschen nicht lesen. Ohne sie kann der Coach "
            "eigene Schüsse nicht von Gegnerschüssen und Nachladen unterscheiden und zählt deshalb nichts. Prüfe mit "
            "`python -m coach hud-check video.mp4`, wo die Anzeige gesucht wird."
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
    directions = shots.get("directions") or {}
    groups = shots.get("shot_groups") or {}
    parts = [
        f"{shots['own_shots']} eigene Schüsse erkannt, bei {measured} ließ sich die Bewegung davor messen: "
        f"{moving} in Bewegung, {shots['still']} im Stillstand ({_pct(ratio)} in Bewegung).",
    ]
    if shots.get("first_measured"):
        parts.append(
            f"Beim ersten Schuss eines Duells (Tap oder Salvenbeginn) warst du in "
            f"{shots['first_moving']} von {shots['first_measured']} Fällen in Bewegung "
            f"({_pct(shots['first_moving_ratio'])})."
        )
    if moving and any(directions.get(k) for k in DIRECTION_TEXT):
        breakdown = ", ".join(f"{directions[k]} {DIRECTION_TEXT[k]}" for k in DIRECTION_TEXT if directions.get(k))
        parts.append(f"Bewegungsrichtung bei den Schüssen in Bewegung: {breakdown}.")
    if any(groups.values()):
        parts.append(
            f"Schussarten: {_n(groups.get('tap', 0), 'Tap', 'Taps')}, {_n(groups.get('burst', 0), 'Burst', 'Bursts')}, "
            f"{_n(groups.get('spray', 0), 'Spray', 'Sprays')}."
        )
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

    if shots.get("reload_sounds"):
        parts.append(f"{_n(shots['reload_sounds'], 'Geräusch beim Nachladen wurde', 'Geräusche beim Nachladen wurden')} "
                     "erkannt und nicht als Schuss gezählt.")
    if shots.get("median_stop_ms") is not None:
        parts.append(f"Bei gestoppten Schüssen lag der Stopp im Mittel {shots['median_stop_ms']} ms vor dem Schuss.")

    validated = shots.get("validated", False)
    if not validated:
        if not shots["calibrated"]:
            step = ("Kalibriere einmalig mit vier kurzen Range-Clips und prüfe danach mit neuen Aufnahmen – "
                    "beides im Browser unter „Kalibrierung“.")
        else:
            step = ("Die Kalibrierung ist bestanden, aber noch nicht an separaten Aufnahmen geprüft. Lade unter "
                    "„Kalibrierung“ neue Range-Clips zur Prüfung hoch.")
        parts.append(f"Experimentell: Diese Messung ist noch nicht an deinen Aufnahmen bestätigt, deshalb gibt es kein Urteil. {step}")
    elif measured < MIN_MEASURED:
        parts.append(f"Für ein Urteil braucht es mindestens {MIN_MEASURED} gemessene Schüsse.")
    elif ratio >= MOVING_RATIO_WEAKNESS:
        fix = "Counter-Strafing in der Range drillen und im Deathmatch bewusst nur im Stillstand schießen."
        lateral, forward = directions.get("lateral", 0), directions.get("forward", 0) + directions.get("diagonal", 0)
        if forward > lateral:
            fix += (" Bei dir passiert es vor allem beim Vorwärtslaufen: W loslassen reicht nicht, "
                    "die Figur rutscht nach – kurz S antippen.")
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
            fix=fix,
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

    if validated and measured >= MIN_MEASURED:
        jumps = directions.get("vertical", 0)
        if jumps >= 2:
            weaknesses.append(schemas.Weakness(
                title="Schüsse im Sprung",
                detail=f"{_n(jumps, 'Schuss fiel', 'Schüsse fielen')} während eines Sprungs oder Falls.",
                why_it_matters="In der Luft ist die Streuung am größten – so ein Schuss trifft fast nie, auch nicht auf kurze Distanz.",
                how_pros_do_it="Pros springen für Info oder um einen Operator zu ködern, geschossen wird erst nach der Landung.",
                fix="Jump-Peeks nur zum Schauen nutzen. Wer schießen will, landet erst und schießt im Stillstand.",
                category="movement",
                priority=len(weaknesses) + 1,
                evidence_moments=_moments_with([e for e in events if e.get("direction") == "vertical"], moments, "moving"),
            ))
        sprays_moving = shots.get("sprays_started_moving", 0)
        if sprays_moving >= 2:
            parts.append(f"{_n(sprays_moving, 'Salve hast', 'Salven hast')} du in Bewegung begonnen – "
                         "bei Sprays kostet das gleich mehrere Kugeln.")
        if not focus and jumps >= 2:
            focus = ["Erst landen, dann schießen"]

    headline = f"{_pct(ratio)} deiner Schüsse in Bewegung"
    if not validated:
        headline = f"Experimentell: {headline}"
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
        progress_note=progress_note(shots, history or []),
    )


def progress_note(shots: dict, history: list[dict]) -> str:
    """Vergleich mit der letzten Analyse, die genug gemessene Schüsse hatte."""
    previous = [h for h in history if h.get("measured", 0) >= 5 and h.get("moving_ratio") is not None]
    if not previous or shots.get("moving_ratio") is None or shots.get("measured", 0) < 5:
        return ""
    last = previous[-1]
    before, now = last["moving_ratio"], shots["moving_ratio"]
    delta = round((now - before) * 100)
    if delta <= -5:
        trend = f"{abs(delta)} Prozentpunkte besser – das Counter-Strafing greift."
    elif delta >= 5:
        trend = f"{delta} Prozentpunkte schlechter – zurück zu den Basics: erst stoppen, dann schießen."
    else:
        trend = "etwa gleich geblieben."
    note = f"Letzte Analyse ({last.get('date', 'vorher')}): {_pct(before)} in Bewegung, jetzt {_pct(now)} – {trend}"
    if bool(last.get("validated")) != bool(shots.get("validated")) or not shots.get("validated"):
        note += " (Experimentell: Mindestens eine der beiden Messungen ist nicht geprüft, der Vergleich ist nur grob.)"
    if len(previous) >= 2:
        series = " → ".join(_pct(h["moving_ratio"]) for h in previous[-4:]) + f" → {_pct(now)}"
        note += f" Verlauf: {series}."
    return note
