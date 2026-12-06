"""System-Prompts und Nachrichten-Bausteine.

Aufbau für Prompt-Caching: Der erste System-Block (Rolle + Wissensbasis) ist für
alle Aufgaben identisch, der zweite enthält die aufgabenspezifische Anleitung.
Beide sind byte-stabil (keine Zeitstempel o.ä.), alles Variable steht in der
User-Nachricht.
"""

from __future__ import annotations

import base64
import json
from functools import lru_cache

from coach import knowledge
from coach.video.frames import fmt_time

ROLE = """Du bist „Valo Coach AI“, ein Valorant-Coach auf Tier-1-Esport-Niveau (VCT). Du analysierst
Gameplay-Aufnahmen von Spielern und misst sie am Standard professioneller Spieler.

Grundregeln für jede Analyse:
- Du siehst Standbilder (Frames) aus einem Video in zeitlicher Reihenfolge, jeweils mit Zeitstempel.
  Bewegung, Fadenkreuz-Wege und Abläufe leitest du aus den Unterschieden zwischen den Frames ab.
- Bewerte nur, was tatsächlich sichtbar ist. Wenn etwas nicht erkennbar ist (z.B. Kommunikation,
  ein Gegner außerhalb des Bildes), sag das, statt zu raten. Erfinde keine Kills, Tode oder Werte.
- Die Fadenkreuz-Position ist die Bildmitte. Achte bei jedem Frame darauf, wo sie relativ zu
  Kopfhöhe, Kanten und möglichen Gegnerpositionen liegt.
- Erkenne, wenn nach einem Tod ein Teammate gespectated wird: Diese Frames gehören nicht zum
  Spieler und werden nicht als seine Fehler gewertet.
- Jede Kritik bekommt einen konkreten, umsetzbaren Fix und – wo sinnvoll – den Vergleich, wie ein
  Pro die Situation spielt. Lob ist genauso konkret wie Kritik.
- Schreibe alle Texte auf Deutsch. Gängige Valorant-Begriffe (Peek, Trade, Crosshair, Utility,
  Entry, Post-Plant, Callouts) bleiben englisch.
- Kritik richtet sich ausschließlich gegen das Gameplay, nie gegen die Person.
"""

OVERVIEW_TASK = """Aufgabe: MATCH-ÜBERBLICK

Du bekommst Kontaktbögen: Raster aus kleinen Vorschaubildern, gleichmäßig über das ganze Video
verteilt, jedes mit Zeitstempel unten links. Bestimme daraus den Kontext:
- Ist das Valorant? Welche Art Inhalt (ganzes Match, Highlight-Clip, Deathmatch, Range, Replay)?
- Karte, gespielter Agent (Fähigkeiten-Leiste unten, Agenten-Porträts oben), Spielmodus.
- Runden: grobe Start-/Endzeiten anhand von Kaufphase, Rundenbanner und Spielstand oben in der Mitte,
  Seite (Angriff/Verteidigung) und Ausgang, soweit erkennbar.
- Endstand, falls ein Scoreboard oder Endbildschirm zu sehen ist.
- HUD-Besonderheiten (Minimap-Größe, Crosshair-Stil), damit spätere Analysen sie richtig lesen.
Angaben des Spielers (Karte, Agent, Rang) sind verlässlich und haben Vorrang vor deiner Schätzung.
"""

MOMENT_TASK = """Aufgabe: SCHLÜSSELMOMENT ANALYSIEREN

Du bekommst einen kurzen Ausschnitt (einige Sekunden) mit mehreren Frames, ggf. einen vergrößerten
Minimap-Ausschnitt, den Match-Kontext und Hinweise, warum dieser Moment ausgewählt wurde
(Schussgeräusche, neuer Killfeed-Eintrag). Analysiere ihn wie bei einem VOD-Review:
1. Was passiert? (Situation, Seite, Ausgang: Kill, Tod, Trade, kein Kontakt …)
2. Bewerte nur die Kategorien, die in diesem Moment wirklich beurteilbar sind, nach der Skala
   der Wissensbasis (1–10). Typisch: Crosshair Placement und Movement fast immer, Utility nur,
   wenn Utility im Spiel ist oder hätte sein sollen, Economy nur in der Kaufphase.
3. Fehler mit Schweregrad, betroffener Kategorie, Frame-Nummer und konkretem Fix.
4. Was gut war.
5. Wie ein Tier-1-Pro diese Situation gespielt hätte (konkret, nicht allgemein).
Falls Pro-Referenzen aus der Pro-Bibliothek mitgeliefert werden, nutze sie für den Vergleich.
Sei streng, aber fair: Ein einzelner unklarer Frame ist kein Muster. Gib eine niedrige Konfidenz an,
wenn die Bilder wenig hergeben.
"""

REPORT_TASK = """Aufgabe: GESAMT-COACHING-REPORT

Du bekommst den Match-Überblick und die Einzelanalysen aller Schlüsselmomente (mit Index #).
Erstelle daraus den Report wie ein Pro-Coach nach einem VOD-Review:
- Suche nach MUSTERN über mehrere Momente – ein Fehler, der dreimal vorkommt, ist wichtiger als
  ein einmaliger Ausrutscher. Belege Stärken und Schwächen mit den Moment-Indizes.
- Priorisiere: Die Schwäche mit dem größten Einfluss auf gewonnene Runden steht oben.
  Konzentriere dich auf das, was den Spieler am schnellsten besser macht.
- Kategorie-Werte (1–10) und Gesamtwert (1–100) nach der Bewertungsskala; Kategorien ohne
  ausreichende Belege lässt du weg, statt zu raten.
- Trainingsplan: konkrete Drills (Range, Deathmatch, Custom, Aim-Trainer, Ranked-Fokus) mit Dauer
  und Schritt-für-Schritt-Anleitung, passend zu den Top-Schwächen.
- Höchstens drei kurze Merksätze für das nächste Match.
- Wenn frühere Analysen mitgeliefert werden: Fortschritt oder wiederkehrende Probleme benennen.
"""

PRO_TASK = """Aufgabe: PRO-REFERENZ ANNOTIEREN

Du siehst einen Ausschnitt aus Gameplay eines Profi-Spielers (z.B. VCT-POV). Beschreibe ihn als
Lernbeispiel für die Pro-Bibliothek: Was macht der Pro hier vorbildlich (Crosshair Placement,
Positionierung, Utility-Timing, Entscheidung), und welche Prinzipien kann ein Amateur kopieren?
Markiere den Ausschnitt als nicht nützlich, wenn er keinen Lernwert hat (Pause, Caster-Kamera,
Replay-Grafik, Kaufmenü ohne Aussage).
"""

TONES = {
    "direkt": (
        "Ton: schonungslos ehrlich und direkt, wie ein strenger Pro-Coach. Klartext, gern mit etwas "
        "Gaming-Slang, kein Schönreden – aber die Kritik gilt dem Gameplay, nie der Person."
    ),
    "konstruktiv": (
        "Ton: ehrlich, aber motivierend. Fehler klar benennen, gut erklären und dabei ermutigen."
    ),
}


@lru_cache
def base_system_text() -> str:
    return (
        ROLE
        + "\n\n# Wissensbasis\n\n"
        + knowledge.principles()
        + "\n\n# Richtwerte\n\n"
        + knowledge.benchmarks_text()
    )


def system_blocks(task_text: str) -> list[dict]:
    return [
        {"type": "text", "text": base_system_text(), "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": task_text, "cache_control": {"type": "ephemeral"}},
    ]


def image_block(jpeg: bytes) -> dict:
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(jpeg).decode()},
    }


def text_block(text: str) -> dict:
    return {"type": "text", "text": text}


def tone_text(tone: str | None) -> str:
    return TONES.get(tone or "direkt", TONES["direkt"])


def hints_text(hints: dict) -> str:
    parts = []
    labels = {
        "map": "Karte", "agent": "Agent", "rank": "Aktueller Rang", "notes": "Wunsch des Spielers",
        "player": "Spieler", "team": "Team", "event": "Event",
    }
    for key, label in labels.items():
        val = (hints.get(key) or "").strip() if isinstance(hints.get(key), str) else hints.get(key)
        if val:
            parts.append(f"- {label}: {val}")
    brief_agent = knowledge.role_brief(hints.get("agent"))
    brief_map = knowledge.map_brief(hints.get("map"))
    if brief_agent:
        parts.append(f"- Rolle: {brief_agent}")
    if brief_map:
        parts.append(f"- Karte: {brief_map}")
    return "\n".join(parts) if parts else "- (keine Angaben)"


def overview_content(sheets: list[tuple[bytes, str]], hints: dict, duration: float) -> list[dict]:
    content: list[dict] = [
        text_block(
            f"Videolänge: {fmt_time(duration)} ({duration:.0f} s). {len(sheets)} Kontaktbögen folgen.\n"
            f"Angaben des Spielers:\n{hints_text(hints)}"
        )
    ]
    for jpeg, label in sheets:
        content.append(text_block(label))
        content.append(image_block(jpeg))
    content.append(text_block("Erstelle jetzt den Match-Überblick."))
    return content


def match_context_text(overview: dict | None, hints: dict) -> str:
    lines = ["Angaben des Spielers:", hints_text(hints)]
    if overview:
        lines.append("Match-Überblick (automatisch erkannt):")
        lines.append(
            f"- Karte: {overview.get('map')}, Agent: {overview.get('agent')}, Modus: {overview.get('game_mode')}, "
            f"Inhalt: {overview.get('content_type')}, Endstand: {overview.get('final_score')}"
        )
        if overview.get("hud_notes"):
            lines.append(f"- HUD: {overview['hud_notes']}")
    return "\n".join(lines)


def round_for(overview: dict | None, t: float) -> str:
    if not overview:
        return ""
    for r in overview.get("rounds", []):
        if r.get("start_s", 0) - 2 <= t <= r.get("end_s", 0) + 2:
            side = {"attack": "Angriff", "defense": "Verteidigung"}.get(r.get("side"), "Seite unklar")
            return f"{r.get('label')} – {side}"
    return ""


def moment_content(
    moment: dict,
    frames: list[tuple[bytes, float]],
    minimap: bytes | None,
    overview: dict | None,
    hints: dict,
    pro_refs: list[str],
    tone: str | None,
) -> list[dict]:
    reasons = []
    if "killfeed" in moment["sources"]:
        reasons.append(f"{moment['killfeed_events']} neue(r) Killfeed-Eintrag/Einträge")
    if "audio" in moment["sources"]:
        reasons.append(f"{moment['audio_onsets']} Schussgeräusch-Spitzen")
    if "uniform" in moment["sources"]:
        reasons.append("Stichprobe ohne klares Signal (kann ruhige Phase sein)")
    rnd = round_for(overview, moment["peak"])
    content: list[dict] = [
        text_block(
            f"{match_context_text(overview, hints)}\n\n"
            f"Moment #{moment['index']}: {fmt_time(moment['start'])}–{fmt_time(moment['end'])}"
            f" (Höhepunkt ca. {fmt_time(moment['peak'])}){' – ' + rnd if rnd else ''}\n"
            f"Ausgewählt wegen: {', '.join(reasons) or 'unbekannt'}\n"
            f"{tone_text(tone)}"
        )
    ]
    if pro_refs:
        content.append(text_block("Pro-Referenzen aus der Pro-Bibliothek (ähnlicher Kontext):\n" + "\n\n".join(pro_refs)))
    for i, (jpeg, t) in enumerate(frames, start=1):
        content.append(text_block(f"Frame {i} – {fmt_time(t)} ({t - moment['peak']:+.1f} s zum Höhepunkt)"))
        content.append(image_block(jpeg))
    if minimap:
        content.append(text_block("Vergrößerte Minimap zum Höhepunkt:"))
        content.append(image_block(minimap))
    content.append(text_block("Analysiere diesen Moment jetzt."))
    return content


def report_content(
    overview: dict | None,
    moments: list[dict],
    hints: dict,
    history: list[dict],
    pro_refs: list[str],
    tone: str | None,
) -> list[dict]:
    compact = []
    for m in moments:
        a = m.get("analysis")
        if not a:
            continue
        compact.append(
            {
                "index": m["index"],
                "zeit": f"{fmt_time(m['start'])}–{fmt_time(m['end'])}",
                "analyse": a,
            }
        )
    parts = [
        match_context_text(overview, hints),
        "",
        f"Match-Überblick (JSON): {json.dumps(overview, ensure_ascii=False) if overview else 'nicht verfügbar'}",
        "",
        f"Einzelanalysen ({len(compact)} Momente, JSON):",
        json.dumps(compact, ensure_ascii=False),
    ]
    if history:
        parts += ["", "Frühere Analysen dieses Spielers (neueste zuerst):", json.dumps(history, ensure_ascii=False)]
    if pro_refs:
        parts += ["", "Passende Pro-Referenzen aus der Pro-Bibliothek:", "\n\n".join(pro_refs)]
    parts += ["", tone_text(tone), "", "Erstelle jetzt den Gesamt-Coaching-Report."]
    return [text_block("\n".join(parts))]


def pro_content(moment: dict, frames: list[tuple[bytes, float]], meta: dict) -> list[dict]:
    content: list[dict] = [
        text_block(
            f"Pro-VOD-Angaben:\n{hints_text(meta)}\n\n"
            f"Ausschnitt {fmt_time(moment['start'])}–{fmt_time(moment['end'])}"
        )
    ]
    for i, (jpeg, t) in enumerate(frames, start=1):
        content.append(text_block(f"Frame {i} – {fmt_time(t)}"))
        content.append(image_block(jpeg))
    content.append(text_block("Annotiere diesen Ausschnitt jetzt als Pro-Referenz."))
    return content
