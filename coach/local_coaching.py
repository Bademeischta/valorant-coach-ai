"""Optionale Referenzsuche und Bericht über lokale Messungen."""

from __future__ import annotations

from coach.llm.schemas import CoachingReport
from coach.local_model import LocalModel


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


def summarize(shot_motion: dict) -> CoachingReport:
    summaries = {
        "no_audio": "Die Aufnahme enthält keine Tonspur für die Suche nach Schusskandidaten.",
        "no_candidates": "In der Tonspur wurden keine Gruppen schussähnlicher Geräusche gefunden.",
        "unmeasurable": "Bei den akustischen Kandidaten ließ sich keine verlässliche Bildbewegung ermitteln.",
        "ok": (
            f"Bei {shot_motion['measured']} von {shot_motion['candidates']} akustischen Kandidaten "
            "konnte die Bildbewegung unmittelbar davor ausgewertet werden."
        ),
    }
    return CoachingReport(
        headline="Lokale VOD-Messung",
        summary=summaries[shot_motion["status"]],
        overall_score=None,
        estimated_level=None,
        category_scores=[],
        strengths=[],
        weaknesses=[],
        training_plan=[],
        next_match_focus=[],
        progress_note="",
    )
