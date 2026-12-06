import json

import pytest

from coach.llm import schemas
from coach.llm.backend import LLMError, MockBackend
from coach.pipeline import AnalysisError, Analyzer
from coach.pro_library import ProLibrary
from coach.report_md import to_markdown


class FlakyBackend(MockBackend):
    """Moment #1 schlägt fehl, Bewertungen außerhalb der Skala werden geliefert."""

    def run(self, req):
        if req.task == "moment" and req.meta.get("index") == 1:
            raise LLMError("Testfehler")
        result, usage = super().run(req)
        if isinstance(result, schemas.MomentAnalysis):
            result.ratings[0].score = 14
            result.key_frame_index = 99
        if isinstance(result, schemas.CoachingReport):
            result.overall_score = 140
            result.weaknesses[0].evidence_moments = [0, 1, 77]
        return result, usage


def test_analyze_end_to_end(settings, synth_video, tmp_path):
    lib = ProLibrary(settings.pro_dir)
    analyzer = Analyzer(settings, backend=FlakyBackend(settings), library=lib)
    steps = []
    result = analyzer.analyze(
        synth_video, tmp_path / "job", hints={"map": "Ascent", "agent": "Jett"},
        progress=lambda f, s: steps.append(f),
    )
    assert steps[-1] == 1.0 and steps == sorted(steps)
    moments = result["moments"]
    assert len(moments) >= 2
    assert moments[1]["analysis"] is None and moments[1]["error"] == "Testfehler"
    ok = moments[0]["analysis"]
    assert ok["ratings"][0]["score"] == 10  # geklemmt
    assert ok["key_frame_index"] == settings.frames_per_moment
    for f in moments[0]["frames"]:
        assert (tmp_path / "job" / "frames" / f["file"]).is_file()
    rep = result["report"]
    assert rep["overall_score"] == 100
    assert 77 not in rep["weaknesses"][0]["evidence_moments"]
    assert 1 not in rep["weaknesses"][0]["evidence_moments"]  # Moment ohne Analyse
    assert result["overview"]["map"] == "Ascent"
    saved = json.loads((tmp_path / "job" / "result.json").read_text())
    assert saved["report"]["headline"] == rep["headline"]
    md = to_markdown(result)
    assert "Was du kacke machst" in md and "#0" in md


def test_prompt_structure_is_cache_friendly(settings, synth_video, tmp_path):
    backend = MockBackend(settings)
    Analyzer(settings, backend=backend).analyze(synth_video, tmp_path / "job")
    tasks = [r.task for r in backend.requests]
    assert tasks[0] == "overview" and tasks[-1] == "report"
    # Erster System-Block ist für alle Aufgaben byte-identisch und gecacht
    first_blocks = {r.system[0]["text"] for r in backend.requests}
    assert len(first_blocks) == 1
    assert all(r.system[0]["cache_control"] == {"type": "ephemeral"} for r in backend.requests)
    moment_req = next(r for r in backend.requests if r.task == "moment")
    images = [b for b in moment_req.content if b["type"] == "image"]
    assert len(images) == settings.frames_per_moment + 1  # + Minimap


def test_not_valorant_aborts(settings, synth_video, tmp_path):
    class NotValo(MockBackend):
        def run(self, req):
            result, usage = super().run(req)
            if isinstance(result, schemas.MatchOverview):
                result.is_valorant = False
            return result, usage

    with pytest.raises(AnalysisError, match="nicht nach Valorant"):
        Analyzer(settings, backend=NotValo(settings)).analyze(synth_video, tmp_path / "job")


def test_all_moments_failing_raises(settings, synth_video, tmp_path):
    class Broken(MockBackend):
        def run(self, req):
            if req.task == "moment":
                raise LLMError("kaputt")
            return super().run(req)

    with pytest.raises(AnalysisError, match="kaputt"):
        Analyzer(settings, backend=Broken(settings)).analyze(synth_video, tmp_path / "job")


def test_pro_ingest_and_retrieval(settings, synth_video, tmp_path):
    lib = ProLibrary(settings.pro_dir)
    analyzer = Analyzer(settings, library=lib)
    res = analyzer.ingest_pro(synth_video, {"player": "ProX", "map": "Ascent", "agent": "Jett"}, max_moments=3)
    assert len(res["added"]) >= 1
    ref = lib.get(res["added"][0])
    assert ref["meta"]["player"] == "ProX" and lib.frame_path(ref["id"]) is not None

    lib.add({"meta": {"map": "Bind", "agent": "Sova"}, "annotation": {"situation_type": "retake", "side": "defense"}})
    assert all(r["meta"]["map"] == "Ascent" for r in lib.retrieve("Ascent", "Jett", k=2))
    # Gleiche Rolle (Duelist) zählt auch ohne gleiche Karte
    assert lib.retrieve(None, "Raze", k=5)
    assert lib.retrieve("Bind", None, situation_types=["retake"], k=1)[0]["meta"]["map"] == "Bind"
    assert "Prinzipien" in ProLibrary.format_ref(ref)

    # Pro-Referenzen landen in der Moment-Analyse
    backend = MockBackend(settings)
    Analyzer(settings, backend=backend, library=lib).analyze(
        synth_video, tmp_path / "job", hints={"map": "Ascent", "agent": "Jett"}
    )
    moment_req = next(r for r in backend.requests if r.task == "moment")
    assert any("Pro-Referenz" in b.get("text", "") for b in moment_req.content if b["type"] == "text")
