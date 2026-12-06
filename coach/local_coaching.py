"""Coaching-Hinweise aus annotierten VOD-Szenen ableiten."""

from __future__ import annotations

from collections import defaultdict

from coach.llm import schemas
from coach.local_model import LocalModel


def analyze_moment(model: LocalModel, frames: list[bytes]) -> dict:
    match = model.predict(frames)
    if match is None:
        return {
            "analysis": None,
            "error": "Keine ausreichend ähnliche Szene in den Trainingsdaten.",
        }

    example, distance = match
    annotation = example.analysis
    analysis = annotation.model_dump()
    analysis.update(
        what_happened=f"Ähnliche Trainingsszene: {annotation.what_happened}",
        confidence="low",
        outcome="unclear",
        side="unknown",
        pov_is_player=None,
    )
    frame_count = len(frames)
    analysis["key_frame_index"] = min(frame_count, max(1, annotation.key_frame_index))
    for mistake in analysis["mistakes"]:
        if mistake["frame_index"] is not None:
            mistake["frame_index"] = min(frame_count, max(1, mistake["frame_index"]))
    for rating in analysis["ratings"]:
        rating["score"] = None
    return {
        "analysis": analysis,
        "model_match": {"source": example.source, "distance": round(distance, 4)},
    }


def summarize(moments: list[dict]) -> schemas.CoachingReport:
    matched = [m for m in moments if m.get("model_match")]
    strengths = defaultdict(set)
    mistakes = defaultdict(list)

    for moment in matched:
        analysis = moment["analysis"]
        for text in analysis["good_points"]:
            strengths[text].add(moment["index"])
        for mistake in analysis["mistakes"]:
            key = mistake["category"], mistake["description"], mistake["fix"]
            mistakes[key].append((moment["index"], analysis["pro_comparison"], mistake))

    top_strengths = sorted(strengths.items(), key=lambda item: (-len(item[1]), item[0]))[:5]
    ranked_mistakes = sorted(
        mistakes.items(), key=lambda item: (-len({i for i, _, _ in item[1]}), item[0]),
    )[:6]
    weaknesses = [
        schemas.Weakness(
            title=schemas.CATEGORY_LABELS[category],
            detail=description,
            why_it_matters=next(
                (m["why_it_matters"] for _, _, m in observations if m["why_it_matters"]),
                "Vergleiche, ob der beschriebene Fehler an den markierten Stellen auch in deiner POV auftritt.",
            ),
            how_pros_do_it=observations[0][1],
            fix=fix,
            category=category,
            priority=priority,
            evidence_moments=sorted({i for i, _, _ in observations}),
        )
        for priority, ((category, description, fix), observations) in enumerate(ranked_mistakes, 1)
    ]
    drills = {}
    for _, observations in ranked_mistakes:
        for _, _, mistake in observations:
            drill = mistake["drill"]
            if drill is not None:
                drills.setdefault((drill["name"], drill["focus"]), drill)

    coverage = f"Für {len(matched)} von {len(moments)} Schlüsselmomenten gibt es ähnliche annotierte Trainingsszenen."
    return schemas.CoachingReport(
        headline="Coaching-Hinweise aus VOD-Vergleichen" if matched else "Keine passenden Trainingsszenen",
        summary=(
            f"{coverage} Die Zeitstempel helfen dir, die Hinweise anhand deiner POV zu überprüfen. "
            "Die visuelle Ähnlichkeit allein belegt keinen Spielfehler."
        ),
        overall_score=None,
        estimated_level=None,
        category_scores=[],
        strengths=[
            schemas.Strength(title="Stärke zum Abgleichen", detail=text, evidence_moments=sorted(indices))
            for text, indices in top_strengths
        ],
        weaknesses=weaknesses,
        training_plan=list(drills.values())[:6],
        next_match_focus=list(dict.fromkeys(w.fix for w in weaknesses))[:3],
        progress_note="",
    )
