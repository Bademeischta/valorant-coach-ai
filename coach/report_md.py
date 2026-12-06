"""Export eines Analyse-Ergebnisses als Markdown."""

from __future__ import annotations

from coach.llm.schemas import CATEGORY_LABELS, SITUATION_LABELS
from coach.video.frames import fmt_time

SEVERITY = {"high": "hoch", "medium": "mittel", "low": "gering"}


def _moment_ref(moments_by_idx: dict, indices: list[int]) -> str:
    refs = [f"#{i} ({fmt_time(moments_by_idx[i]['peak'])})" for i in indices if i in moments_by_idx]
    return ", ".join(refs)


def to_markdown(result: dict, tone: str | None = None) -> str:
    rep = result.get("report", {})
    ov = result.get("overview") or {}
    moments = result.get("moments", [])
    by_idx = {m["index"]: m for m in moments}
    tone = tone or result.get("tone")
    local = result.get("backend") == "local"
    weak_title = "Was du kacke machst" if tone == "direkt" else "Woran du arbeiten musst"
    if local:
        weak_title = "Mögliche Fehler zum Überprüfen"

    lines = [
        "# Valorant Coach AI – Analyse",
        "",
        f"**{rep.get('headline', '')}**",
        "",
        f"- Karte: {ov.get('map', '–')} · Agent: {ov.get('agent', '–')} · Modus: {ov.get('game_mode', '–')}"
        f" · Endstand: {ov.get('final_score', '–')}",
        "",
        rep.get("summary", ""),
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
        strength_title = "Mögliche Stärken" if local else "Was du gut machst"
        lines += ["", f"## {strength_title}", ""]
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

    lines += ["", "## Schlüsselmomente", ""]
    for m in moments:
        a = m.get("analysis")
        head = f"### #{m['index']} · {fmt_time(m['start'])}–{fmt_time(m['end'])}"
        if not a:
            lines += [head, "", f"_Nicht analysiert: {m.get('error', 'unbekannt')}_", ""]
            continue
        lines += [f"{head} · {a['title']}", ""]
        if not local:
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
