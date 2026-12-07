"""Export eines Analyse-Ergebnisses als Markdown."""

from __future__ import annotations

from coach.llm.schemas import CATEGORY_LABELS, SITUATION_LABELS
from coach.video.frames import fmt_time

SEVERITY = {"high": "hoch", "medium": "mittel", "low": "gering"}
SHOT_MOTION_STATE = {"high": "starke Bildbewegung", "low": "geringe Bildbewegung", "unknown": "unklar"}
SHOT_MOTION_STATUS = {
    "no_audio": "Das Video enthält keine Tonspur.",
    "no_candidates": "In der Tonspur wurden keine Schusskandidaten gefunden.",
    "unmeasurable": "Für die Schusskandidaten war keine Bildmessung möglich.",
}


def _moment_ref(moments_by_idx: dict, indices: list[int]) -> str:
    refs = [f"#{i} ({fmt_time(moments_by_idx[i]['peak'])})" for i in indices if i in moments_by_idx]
    return ", ".join(refs)


def _shot_motion_lines(metric: dict) -> list[str]:
    lines = [
        "## Bildbewegung vor Schusskandidaten",
        "",
        "Die Zeitpunkte stammen aus der Tonspur. Auch andere laute Geräusche können als Kandidaten auftauchen. "
        "Optischer Fluss schätzt, wie stark sich das Bild kurz davor verändert. "
        "Kameraschwenks und Animationen können das Signal beeinflussen.",
        "",
    ]
    if status := SHOT_MOTION_STATUS.get(metric["status"]):
        lines += [status, ""]
    lines.append(
        f"- {metric['measured']} von {metric['candidates']} Schusskandidaten eindeutig eingestuft"
        f" · {metric['unknown']} unklar"
    )
    if metric["measured"]:
        lines.append(f"- {metric['high']} mit starker und {metric['low']} mit geringer Bildbewegung")
        if metric["high_ratio"] is not None:
            percentage = f"{100 * metric['high_ratio']:.1f}".replace(".", ",").removesuffix(",0")
            lines.append(f"- {percentage} % der eindeutig eingestuften Kandidaten mit starker Bildbewegung")
    if events := metric.get("events"):
        lines += ["", "### Zeitpunkte im Video", ""]
        lines += [
            f"- {fmt_time(event['time'])} · {SHOT_MOTION_STATE.get(event['state'], SHOT_MOTION_STATE['unknown'])}"
            for event in events
        ]
    return [*lines, ""]


SHOT_MOVEMENT = {"moving": "in Bewegung", "still": "im Stillstand", "unclear": "unklar"}
SHOTS_STATUS = {
    "no_audio": "Das Video enthält keine Tonspur.",
    "no_candidates": "In der Tonspur wurden keine Schussgeräusche gefunden.",
    "ammo_unreadable": "Die Munitionsanzeige war nicht lesbar – ohne sie werden keine eigenen Schüsse gezählt.",
    "no_own_shots": "Bei keinem Schussgeräusch ist die Munition gesunken – kein eigener Schuss bestätigt.",
    "unmeasurable": "Bei keinem eigenen Schuss ließ sich die Bewegung davor sicher messen.",
}


def _pct(value: float) -> str:
    return f"{100 * value:.1f}".replace(".", ",").removesuffix(",0") + " %"


def _shots_lines(metric: dict) -> list[str]:
    validated = metric.get("validated", False)
    lines = [
        "",
        "## Schüsse in Bewegung" + ("" if validated else " (experimentell)"),
        "",
        "Ein Geräusch zählt nur als eigener Schuss, wenn die Munition direkt danach sinkt – Nachladen und "
        "Gegnerschüsse fallen raus. Gemessen wird die Körperbewegung unmittelbar vor dem Schuss; "
        "Kameradrehung (Maus) zählt nicht.",
        "",
    ]
    if not validated:
        lines += [f"_Noch nicht an deinen Aufnahmen geprüft – kein Urteil. {metric.get('calibration_note') or ''}_", ""]
    if status := SHOTS_STATUS.get(metric["status"]):
        lines += [status, ""]
    lines.append(
        f"- {metric['own_shots']} eigene Schüsse (per Munition bestätigt) von {metric['candidates']} Schussgeräuschen"
        f" · {metric['measured']} gemessen · {metric['unclear']} unklar"
    )
    if metric.get("reload_sounds"):
        lines.append(f"- {metric['reload_sounds']} Nachlade-Geräusche erkannt und nicht gezählt")
    if metric["measured"]:
        lines.append(f"- {metric['moving']} in Bewegung, {metric['still']} im Stillstand"
                     f" → **{_pct(metric['moving_ratio'])} in Bewegung**")
    if metric.get("median_stop_ms") is not None:
        lines.append(f"- Stopp im Mittel {metric['median_stop_ms']} ms vor dem Schuss")
    if metric.get("flicks"):
        lines.append(f"- {metric['flicks']} {'Schuss' if metric['flicks'] == 1 else 'Schüsse'} direkt nach einem Flick")
    if setup := metric.get("setup"):
        geo = setup["geometry"]
        x0, y0, x1, y1 = geo["content"]
        lines.append(f"- Spielbild {x1 - x0}×{y1 - y0} ({geo['aspect']}:1)"
                     f"{', Balken abgeschnitten' if geo['letterboxed'] else ''} · Sichtfeld {setup['hfov_deg']}°"
                     f" ({setup['sources'].get('hfov')}) · Munitionsanzeige lesbar bei "
                     f"{_pct(metric['ammo']['readable_ratio'])} der Geräusche"
                     + (f" · Ton {setup['av_offset_ms']:+d} ms versetzt (ausgeglichen)" if setup.get("av_offset_ms") else ""))
    if events := metric.get("events"):
        lines += ["", "### Eigene Schüsse", ""]
        for e in events:
            ammo = e.get("ammo") or [None, None]
            ammo_text = f" · Munition {ammo[0]} → {ammo[1]}" if ammo[0] is not None and ammo[1] is not None else ""
            lines.append(f"- {fmt_time(e['time'])} · {SHOT_MOVEMENT.get(e['movement'], 'unklar')}"
                         + (" · nach Flick" if e.get("flick") else "") + ammo_text)
    return [*lines, ""]


def _reference_lines(match: dict, annotation: dict) -> list[str]:
    description = annotation.get("what_happened", "").removeprefix("Ähnliche Trainingsszene: ")
    lines = ["**Ähnliche Trainingsszene**", "", f"Quelle {match['source']}", "", annotation["title"], "", description, ""]
    lines += [f"- {point}" for point in annotation.get("good_points", [])]
    for mistake in annotation.get("mistakes", []):
        fix = f" · {mistake['fix']}" if mistake.get("fix") else ""
        lines.append(f"- {mistake['description']}{fix}")
    if comparison := annotation.get("pro_comparison"):
        lines += ["", f"**Coaching-Notiz zur Referenz.** {comparison}"]
    return [*lines, ""]


def to_markdown(result: dict, tone: str | None = None) -> str:
    ov = result.get("overview") or {}
    moments = result.get("moments", [])
    by_idx = {m["index"]: m for m in moments}
    tone = tone or result.get("tone")
    local = result.get("backend") == "local"
    rep = result.get("report", {})
    summary = rep.get("summary", "")
    metrics = result.get("metrics") or {}
    if local and "shots" not in metrics:
        # Ältere lokale Reports enthalten kopierte Referenz-Annotationen als Stärken/Schwächen.
        # Die zeigen wir nicht als Aussage über den Spieler, nur die Zusammenfassung.
        rep = {}
    weak_title = "Was du kacke machst" if tone == "direkt" else "Woran du arbeiten musst"

    lines = [
        "# Valorant Coach AI – Analyse",
        "",
        f"**{result.get('report', {}).get('headline', '')}**",
        "",
        f"- Karte: {ov.get('map', '–')} · Agent: {ov.get('agent', '–')} · Modus: {ov.get('game_mode', '–')}"
        f" · Endstand: {ov.get('final_score', '–')}",
        "",
        summary,
        "",
    ]
    if rep.get("overall_score") is not None:
        lines[4:4] = [
            f"- Gesamtwert: **{rep['overall_score']}/100** · Geschätztes Niveau: **{rep.get('estimated_level')}**"
        ]
    if rep.get("category_scores"):
        lines += ["## Kategorien", "", "| Kategorie | Wert | Einschätzung |", "|---|---|---|"]
    for c in rep.get("category_scores", []):
        lines.append(f"| {CATEGORY_LABELS.get(c['category'], c['category'])} | {c['score']}/10 | {c['verdict']} |")

    if rep.get("strengths"):
        lines += ["", "## Was du gut machst", ""]
    for s in rep.get("strengths", []):
        ev = _moment_ref(by_idx, s.get("evidence_moments", []))
        lines.append(f"- **{s['title']}** – {s['detail']}" + (f" _(Belege: {ev})_" if ev else ""))

    if rep.get("weaknesses"):
        lines += ["", f"## {weak_title}", ""]
    for w in rep.get("weaknesses", []):
        ev = _moment_ref(by_idx, w.get("evidence_moments", []))
        lines += [
            f"### {w.get('priority')}. {w['title']} ({CATEGORY_LABELS.get(w['category'], w['category'])})",
            "",
            w["detail"],
            "",
            f"- **Warum das wichtig ist:** {w['why_it_matters']}",
            f"- **So machen es Pros:** {w['how_pros_do_it']}",
            f"- **Fix:** {w['fix']}",
        ]
        if ev:
            lines.append(f"- **Belege:** {ev}")
        lines.append("")

    if rep.get("training_plan"):
        lines += ["## Trainingsplan", ""]
    for d in rep.get("training_plan", []):
        lines.append(
            f"- **{d['name']}** ({d['where']}, {d['duration_min']} min, Fokus: "
            f"{CATEGORY_LABELS.get(d['focus'], d['focus'])}) – {d['instructions']}"
        )

    if rep.get("next_match_focus"):
        lines += ["", "## Fokus fürs nächste Match", ""]
        lines += [f"{i}. {f}" for i, f in enumerate(rep["next_match_focus"], start=1)]

    if rep.get("progress_note"):
        lines += ["", "## Fortschritt", "", rep["progress_note"]]

    if metric := metrics.get("shots"):
        lines.extend(_shots_lines(metric))
    elif metric := metrics.get("shot_motion"):  # Reports aus der Vorgängerversion
        lines.extend(_shot_motion_lines(metric))

    lines += ["", "## Schlüsselmomente", ""]
    if error := result.get("reference_error"):
        lines += [error, ""]
    for m in moments:
        a = m.get("analysis")
        head = f"### #{m['index']} · {fmt_time(m['start'])}–{fmt_time(m['end'])}"
        if local:
            lines += [head, ""]
            if match := m.get("model_match"):
                if annotation := match.get("reference") or a:
                    lines.extend(_reference_lines(match, annotation))
            if error := m.get("error"):
                lines += [error, ""]
            continue
        if not a:
            lines += [head, "", f"_Nicht analysiert: {m.get('error', 'unbekannt')}_", ""]
            continue
        lines += [f"{head} · {a['title']}", ""]
        lines += [
            f"_{SITUATION_LABELS.get(a['situation_type'], a['situation_type'])} · Ausgang: {a['outcome']}"
            f" · Konfidenz: {a['confidence']}_",
            "",
        ]
        lines += [a["what_happened"], ""]
        if match := m.get("model_match"):
            lines.append(f"- Trainingsreferenz: {match['source']}")
        for mk in a.get("mistakes", []):
            lines.append(f"- ❌ ({SEVERITY.get(mk['severity'], mk['severity'])}) {mk['description']} → **{mk['fix']}**")
        for g in a.get("good_points", []):
            lines.append(f"- ✅ {g}")
        if a.get("pro_comparison"):
            lines.append(f"- 🏆 Pro-Vergleich: {a['pro_comparison']}")
        lines.append("")

    usage = result.get("usage", {})
    if usage and not local:
        lines += [
            "---",
            f"_{usage.get('calls', 0)} KI-Aufrufe · geschätzte Kosten ca. ${usage.get('estimated_cost_usd', 0):.2f}"
            f" · Backend: {result.get('backend')}_",
        ]
    return "\n".join(lines) + "\n"
