"""Strukturierte Ausgaben der KI (werden per Structured Outputs erzwungen).

Bewusst ohne harte Zahlengrenzen (ge/le): die Grenzen stehen in den Beschreibungen,
geklemmt wird nach dem Parsen – so scheitert eine Antwort nie an einer 11 statt 10.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Category = Literal[
    "crosshair_placement",
    "aim_mechanics",
    "movement",
    "positioning",
    "utility",
    "game_sense",
    "teamplay",
    "economy",
]

CATEGORY_LABELS: dict[str, str] = {
    "crosshair_placement": "Crosshair Placement",
    "aim_mechanics": "Aim & Mechanik",
    "movement": "Movement & Peeking",
    "positioning": "Positionierung",
    "utility": "Utility",
    "game_sense": "Game Sense",
    "teamplay": "Teamplay & Trades",
    "economy": "Economy",
}

SituationType = Literal[
    "opening_duel",
    "entry",
    "trade",
    "site_hold",
    "retake",
    "post_plant",
    "clutch",
    "lurk",
    "rotation",
    "utility_execute",
    "eco_or_force",
    "buy_phase",
    "deathmatch_duel",
    "other",
]

SITUATION_LABELS: dict[str, str] = {
    "opening_duel": "Eröffnungsduell",
    "entry": "Entry",
    "trade": "Trade",
    "site_hold": "Site halten",
    "retake": "Retake",
    "post_plant": "Post-Plant",
    "clutch": "Clutch",
    "lurk": "Lurk",
    "rotation": "Rotation",
    "utility_execute": "Utility/Execute",
    "eco_or_force": "Eco/Force",
    "buy_phase": "Kaufphase",
    "deathmatch_duel": "Deathmatch-Duell",
    "other": "Sonstiges",
}

Side = Literal["attack", "defense", "unknown"]


# --------------------------------------------------------------------------
# Match-Überblick
# --------------------------------------------------------------------------
class RoundInfo(BaseModel):
    start_s: float = Field(description="Ungefährer Start der Runde in Sekunden im Video")
    end_s: float = Field(description="Ungefähres Ende der Runde in Sekunden im Video")
    label: str = Field(description="z.B. 'Runde 7 (Stand 4:2)' oder 'unbekannt'")
    side: Side
    outcome: Literal["win", "loss", "unknown"]
    notes: str = Field(description="Kurze Notiz (Buy-Typ, Plant, auffällige Ereignisse) oder leer")


class MatchOverview(BaseModel):
    is_valorant: bool = Field(description="Ist das überhaupt Valorant-Gameplay?")
    content_type: Literal["match", "highlight_clip", "deathmatch", "range_training", "replay", "other"]
    map: str = Field(description="Kartenname oder 'unbekannt'")
    agent: str = Field(description="Gespielter Agent des aufnehmenden Spielers oder 'unbekannt'")
    game_mode: str = Field(description="z.B. Competitive, Unrated, Premier, Deathmatch, Custom oder 'unbekannt'")
    final_score: str = Field(description="Endstand aus Sicht des Spielers, z.B. '13:9', oder 'unbekannt'")
    rounds: list[RoundInfo] = Field(description="Erkannte Runden, so gut es geht (leer, wenn nicht erkennbar)")
    hud_notes: str = Field(description="Besonderheiten im HUD (Minimap-Größe/-Position, Crosshair-Stil, Auflösung)")
    observations: list[str] = Field(description="Erste allgemeine Beobachtungen zum Spielstil (max. 5)")


# --------------------------------------------------------------------------
# Analyse eines Moments
# --------------------------------------------------------------------------
class CategoryRating(BaseModel):
    category: Category
    score: int | None = Field(description="1–10 nach Bewertungsskala, null wenn in diesem Moment nicht beurteilbar")
    comment: str = Field(description="Begründung mit Bezug auf konkrete Frames")


class Drill(BaseModel):
    name: str
    where: str = Field(description="z.B. Range, Deathmatch, Team-Deathmatch, Custom Game, Aim-Trainer, Ranked")
    duration_min: int
    focus: Category
    instructions: str = Field(description="Schritt-für-Schritt-Anleitung")


class Mistake(BaseModel):
    description: str = Field(description="Was genau falsch lief (konkret, beobachtbar)")
    severity: Literal["low", "medium", "high"]
    category: Category
    fix: str = Field(description="Konkrete Korrektur, die man im nächsten Match umsetzen kann")
    frame_index: int | None = Field(description="Nummer des Frames, in dem man den Fehler sieht (1-basiert) oder null")
    why_it_matters: str | None = None
    drill: Drill | None = None


class MomentAnalysis(BaseModel):
    title: str = Field(description="Knackiger Titel, max. 8 Wörter")
    situation_type: SituationType
    outcome: Literal["kill", "multi_kill", "death", "kill_then_death", "survived", "no_engagement", "unclear"]
    side: Side
    pov_is_player: bool | None = Field(description="false, wenn hier nur ein Teammate gespectated wird")
    what_happened: str = Field(description="Sachliche Beschreibung des Ablaufs über die Frames hinweg")
    ratings: list[CategoryRating] = Field(description="Nur Kategorien, die hier sinnvoll beurteilbar sind")
    mistakes: list[Mistake]
    good_points: list[str] = Field(description="Was gut gemacht wurde (konkret)")
    pro_comparison: str = Field(description="Wie ein Tier-1-Pro diese Situation gespielt hätte")
    key_frame_index: int = Field(description="Aussagekräftigster Frame (1-basiert)")
    confidence: Literal["low", "medium", "high"]
    tags: list[str] = Field(description="Kurze Schlagworte, z.B. Callout/Bereich, Waffe")


# --------------------------------------------------------------------------
# Gesamtreport
# --------------------------------------------------------------------------
class CategoryScore(BaseModel):
    category: Category
    score: int = Field(description="1–10 nach Bewertungsskala")
    verdict: str = Field(description="Ein bis zwei Sätze Begründung")


class Strength(BaseModel):
    title: str
    detail: str
    evidence_moments: list[int] = Field(description="Indizes der Momente (#), die das belegen")


class Weakness(BaseModel):
    title: str
    detail: str = Field(description="Was genau passiert, mit Muster über mehrere Momente")
    why_it_matters: str = Field(description="Warum das Runden kostet")
    how_pros_do_it: str = Field(description="Wie Pros es machen")
    fix: str = Field(description="Konkrete Übung/Gewohnheit zur Korrektur")
    category: Category
    priority: int = Field(description="1 = wichtigste Baustelle, 2, 3 ...")
    evidence_moments: list[int] = Field(description="Indizes der Momente (#), die das belegen")


class CoachingReport(BaseModel):
    headline: str = Field(description="Eine knackige Zeile als Fazit")
    summary: str = Field(description="Zusammenfassung in 4–7 Sätzen")
    overall_score: int | None = Field(description="Gesamtwert 1–100")
    estimated_level: str | None = Field(description="Geschätzte Rang-Spanne, z.B. 'Gold–Platin'")
    category_scores: list[CategoryScore]
    strengths: list[Strength] = Field(description="3–5 Stärken")
    weaknesses: list[Weakness] = Field(description="3–6 Schwächen, nach Priorität sortiert")
    training_plan: list[Drill] = Field(description="4–6 Drills für die nächste Woche")
    next_match_focus: list[str] = Field(description="Max. 3 kurze Merksätze fürs nächste Match")
    progress_note: str = Field(description="Vergleich mit früheren Analysen oder leer, wenn keine vorliegen")


# --------------------------------------------------------------------------
# Pro-Referenz (für die Pro-Bibliothek)
# --------------------------------------------------------------------------
class ProAnnotation(BaseModel):
    is_useful_reference: bool = Field(description="false bei Pausen, Replays, Kamera-Schnitten ohne Lernwert")
    title: str
    situation_type: SituationType
    side: Side
    area: str = Field(description="Bereich/Callout auf der Karte oder 'unbekannt'")
    description: str = Field(description="Was der Pro macht und warum es funktioniert")
    key_principles: list[str] = Field(description="Übertragbare Prinzipien (3–5), die Amateure kopieren können")
    crosshair_notes: str
    positioning_notes: str
    utility_notes: str
    tags: list[str]
    key_frame_index: int = Field(description="Aussagekräftigster Frame (1-basiert)")
