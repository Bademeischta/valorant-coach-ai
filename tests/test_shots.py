import json

import numpy as np
import pytest

from coach.config import Settings
from coach.local_coaching import summarize
from coach.pipeline import Analyzer
from coach.video.audio import analyze_audio
from coach.video.metrics import shot_metrics
from coach.video.probe import probe_video
from coach.video.shots import (
    Camera,
    Thresholds,
    classify_movement,
    fit_rotation,
    load_calibration,
    load_thresholds,
    residual_angles,
    rotation_angle,
    viewmodel_speed,
)
from tests import synth_pov as sp
from tests.conftest import POV_SHOTS, shot_events


def _analyze(video, times, thresholds=None):
    return shot_events(video, times, thresholds=thresholds)


# --------------------------------------------------------------------- Geometrie
def test_rotation_fit_recovers_camera_turn_independent_of_depth():
    rng = np.random.default_rng(0)
    camera = Camera(320, 180, 103.0)
    points = np.column_stack([rng.uniform(10, 310, 80), rng.uniform(10, 170, 80)])
    before = camera.bearings(points)
    yaw = np.radians(4.0)
    rot = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    after = before @ rot.T
    fitted = fit_rotation(before, after)
    assert rotation_angle(fitted) == pytest.approx(4.0, abs=1e-6)
    assert residual_angles(fitted, before, after).max() < 1e-6


def test_classify_movement_rules():
    thr = Thresholds()
    assert classify_movement(40.0, None, thr) == "moving"
    assert classify_movement(2.0, None, thr) == "still"
    assert classify_movement(8.0, None, thr) == "unclear"
    assert classify_movement(None, None, thr) == "unclear"
    # Waffen-Wippen zählt nur mit kalibrierter Schwelle – und nur, wenn die Bildmessung nicht eindeutig
    # ist (Nachlade-/Inspect-Animationen und Nachschwingen nach Counter-Strafes sähen sonst wie Laufen aus)
    assert classify_movement(2.0, 0.5, thr) == "still"
    calibrated = Thresholds(moving_bob=0.15, still_bob=0.05)
    assert classify_movement(2.0, 29.0, calibrated) == "still"     # Bild sagt klar "steht"
    assert classify_movement(40.0, 0.01, calibrated) == "moving"   # Bild sagt klar "läuft"
    assert classify_movement(8.0, 0.5, calibrated) == "moving"     # Graubereich: Wippen entscheidet
    assert classify_movement(8.0, 0.01, calibrated) == "still"
    assert classify_movement(None, 0.5, calibrated) == "moving"
    assert classify_movement(None, 0.01, calibrated) == "still"


def test_load_thresholds_falls_back_to_defaults(tmp_path):
    assert load_thresholds(tmp_path / "missing.json") == (Thresholds(), False)
    broken = tmp_path / "broken.json"
    broken.write_text("{nope", encoding="utf-8")
    assert load_thresholds(broken) == (Thresholds(), False)
    good = tmp_path / "calibration.json"
    good.write_text(json.dumps({"version": 2, "passed": True,
                                "thresholds": {"moving_translation_dps": 20.0, "unknown_key": 1}}), encoding="utf-8")
    thr, calibrated = load_thresholds(good)
    assert calibrated and thr.moving_translation_dps == 20.0 and thr.flick_dps == Thresholds().flick_dps
    failed = tmp_path / "failed.json"
    failed.write_text(json.dumps({"version": 2, "passed": False, "failures": ["x"],
                                  "thresholds": {"moving_translation_dps": 20.0}}), encoding="utf-8")
    assert load_thresholds(failed) == (Thresholds(), False)


# ------------------------------------------------------------ Gerenderte POV
def test_separates_body_movement_from_mouse_movement(pov_video):
    s = POV_SHOTS
    times = s["still"] + s["moving"] + s["flick"] + s["counter_strafe"] + s["enemy"]
    events = {e["time"]: e for e in _analyze(pov_video, times)}

    for t in s["still"] + s["counter_strafe"]:
        assert events[t]["movement"] == "still", events[t]
        assert events[t]["flick"] is False
    for t in s["moving"]:
        assert events[t]["movement"] == "moving", events[t]
        assert events[t]["translation_dps"] > 30
    # Flick: starke Kameradrehung, aber keine Körperbewegung → kein Fehler
    flick = events[s["flick"][0]]
    assert flick["movement"] == "still" and flick["flick"] is True
    assert flick["rotation_dps"] > 120 and flick["translation_dps"] < 6


def test_detects_own_shots_and_ignores_enemy_fire(pov_video):
    s = POV_SHOTS
    own_times = s["still"] + s["moving"] + s["flick"] + s["counter_strafe"]
    events = {e["time"]: e for e in _analyze(pov_video, own_times + s["enemy"])}
    assert all(events[t]["own"] is True for t in own_times)
    assert events[s["enemy"][0]]["own"] is False


def test_audio_candidates_include_single_taps(synth_video):
    analysis = analyze_audio(synth_video)
    # Einzelschuss bei 45 s ist kein Gefechtsfenster, aber ein Schusskandidat
    assert any(abs(t - 45.0) < 0.05 for t in analysis.onsets)
    assert not any(abs(t - 45.0) < 0.05 for t in analysis.cluster_onsets)
    assert analysis.shot_candidates(3) == sorted(analysis.shot_candidates(3))
    assert len(analysis.shot_candidates(3)) == 3


def test_metrics_and_coaching_from_pov(pov_video, tmp_path):
    settings = Settings(data_dir=tmp_path, _env_file=None)
    info = probe_video(pov_video)
    candidates = analyze_audio(pov_video).shot_candidates(100)
    metrics = shot_metrics(info, candidates, settings)
    assert metrics["status"] == "ok"
    assert metrics["own_shots"] == 6 and metrics["other_sounds"] == 1
    assert metrics["moving"] == 2 and metrics["still"] == 4
    assert metrics["moving_ratio"] == pytest.approx(2 / 6)
    assert metrics["flicks"] == 1
    assert [e["time"] for e in metrics["events"]] == sorted(e["time"] for e in metrics["events"])

    # Nicht geprüft: Zahlen ja, Urteil nein (auch wenn kalibriert)
    report = summarize(metrics, [])
    assert report.headline.startswith("Experimentell") and not report.weaknesses
    report = summarize({**metrics, "calibrated": True, "measured": 10, "moving": 4, "still": 6, "moving_ratio": 0.4}, [])
    assert report.headline.startswith("Experimentell") and not report.weaknesses and not report.training_plan

    # Kalibriert UND an separaten Aufnahmen geprüft, genug Schüsse, hoher Anteil → Schwäche + Drills
    validated = {**metrics, "calibrated": True, "validated": True, "measured": 10, "moving": 4, "still": 6,
                 "moving_ratio": 0.4}
    moments = [{"index": 0, "start": 2.5, "end": 4.0}, {"index": 1, "start": 0.0, "end": 2.0}]
    report = summarize(validated, moments)
    assert report.weaknesses[0].title == "Schüsse in Bewegung"
    assert report.weaknesses[0].evidence_moments == [0]
    assert report.training_plan and report.next_match_focus

    clean = {**validated, "moving": 0, "still": 10, "moving_ratio": 0.0}
    report = summarize(clean, moments)
    assert report.strengths and not report.weaknesses


def test_local_analysis_end_to_end_with_calibration(pov_video, tmp_path):
    settings = Settings(data_dir=tmp_path / "data", llm_concurrency=2, _env_file=None)
    settings.data_dir.mkdir(parents=True)
    settings.calibration_path.write_text(
        json.dumps({"version": 2, "passed": True, "thresholds": Thresholds().to_dict()}), encoding="utf-8")
    result = Analyzer(settings).analyze(pov_video, tmp_path / "job")
    shots = result["metrics"]["shots"]
    assert shots["calibrated"] is True and shots["validated"] is False and shots["own_shots"] == 6
    assert shots["experimental"] is True
    assert result["report"]["headline"].startswith("Experimentell")
    assert result["report"]["weaknesses"] == []


def test_counter_strafe_stop_shortly_before_shot_counts_as_still(tmp_path):
    shots = [1.2]
    video = sp.render(sp.Scenario(2.0, sp.counter_strafe_before(shots, stop_before=0.10), own_shots=shots), tmp_path / "cs.mp4")
    event = _analyze(video, shots)[0]
    assert event["movement"] == "still" and event["own"] is True


def test_viewmodel_speed_has_no_offset_for_odd_crop_sizes():
    # 1920×1324 ergibt z.B. einen 129 px hohen Waffenausschnitt; phaseCorrelate meldete dort 0,5 px
    # Verschiebung zwischen identischen Bildern → Stehen sah wie Waffen-Wippen aus.
    rng = np.random.default_rng(3)
    for shape in [(129, 160), (131, 157), (97, 203), (128, 160)]:
        img = rng.integers(0, 255, shape).astype(np.uint8)
        assert viewmodel_speed(img, img, 1 / 30) < 1e-6, shape
        assert viewmodel_speed(img, np.roll(img, 3, axis=1), 1 / 30) > 0.3, shape


def test_calibration_only_applies_to_same_aspect_ratio(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"version": 2, "passed": True, "aspect": 1.778, "validation": {"passed": True},
                                "thresholds": Thresholds(moving_bob=0.06, still_bob=0.04).to_dict()}), encoding="utf-8")
    state = load_calibration(path)
    assert state.calibrated and state.validated and state.aspect == pytest.approx(1.778)
    assert state.for_aspect(1.77) is state
    other = state.for_aspect(1920 / 1324)
    assert not other.calibrated and not other.validated and other.thresholds == Thresholds()
    assert "1.78:1" in other.reason and "1.45:1" in other.reason
