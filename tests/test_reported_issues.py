"""Regressionstests für die Befunde aus dem Review von a6eb28a (echte Replays).

1. Nachladen wurde als eigener Schuss gezählt, und ein einzelner Schuss machte eine Kette
   abgelehnter Geräusche zur Salve.
2. Ein Stopp 70 ms vor dem Schuss wurde wegen älterer Frames als Bewegung gewertet.
3. Eine Kalibrierung ohne Trennschärfe (derselbe Clip als "stehend" und "laufend")
   wurde trotzdem aktiv geladen.
"""

import pytest

from coach.calibration import CalibrationError, calibrate, save_calibration
from coach.config import Settings
from coach.video.audio import analyze_audio
from coach.video.metrics import shot_metrics
from coach.video.probe import probe_video
from coach.video.shots import load_thresholds
from tests import synth_pov as sp
from tests.conftest import shot_events


def _settings(tmp_path):
    return Settings(data_dir=tmp_path / "data", _env_file=None)


def _metrics(video, tmp_path):
    return shot_metrics(probe_video(video), analyze_audio(video).shot_candidates(100), _settings(tmp_path))


# ---------------------------------------------------------------- Befund 1
def test_reload_is_not_counted_as_own_shot(tmp_path):
    # Wie im echten Replay: Munition springt beim Nachladen hoch (6 → 12)
    scenario = sp.Scenario(4.0, sp.still(), own_shots=[0.8, 1.3], reloads=[(2.6, 12)], start_ammo=8)
    m = _metrics(sp.render(scenario, tmp_path / "reload.mp4"), tmp_path)
    own_times = [round(e["time"], 1) for e in m["events"]]
    assert 2.6 not in own_times, m["events"]
    assert m["own_shots"] == 2


def test_one_own_shot_does_not_turn_following_sounds_into_a_salvo(tmp_path):
    # Eigener Schuss, danach eine Kette fremder Schüsse im Abstand < 0,22 s
    scenario = sp.Scenario(3.0, sp.still(), own_shots=[1.0], enemy_shots=[1.15, 1.3, 1.45, 1.6])
    m = _metrics(sp.render(scenario, tmp_path / "chain.mp4"), tmp_path)
    assert [round(e["time"], 2) for e in m["events"]] == [1.0]
    assert m["own_shots"] == 1


# ---------------------------------------------------------------- Befund 2
@pytest.mark.parametrize("fps,stop_before", [(30, 0.07), (60, 0.07), (60, 0.05)])
def test_short_stop_before_shot_counts_as_still(tmp_path, fps, stop_before):
    shots = [1.2]
    scenario = sp.Scenario(2.0, sp.counter_strafe_before(shots, stop_before=stop_before), own_shots=shots, fps=fps)
    video = sp.render(scenario, tmp_path / "cs.mp4")
    event = shot_events(video, shots, _settings(tmp_path))[0]
    assert event["movement"] == "still", event


# ---------------------------------------------------------------- Befund 3
@pytest.fixture(scope="module")
def still_clip(tmp_path_factory):
    shots = [1.0, 1.6, 2.2, 2.8, 3.4, 4.0]
    return sp.render(sp.Scenario(4.6, sp.still(), own_shots=shots), tmp_path_factory.mktemp("cal") / "still.mp4")


def test_same_clip_as_still_and_moving_is_rejected(still_clip, tmp_path):
    with pytest.raises(CalibrationError):
        calibrate({"still": [still_clip], "moving": [still_clip]}, _settings(tmp_path))


def test_weak_calibration_is_saved_but_not_active(still_clip, tmp_path):
    # Zwei verschiedene Clips, aber beide im Stand → "laufend" ist falsch etikettiert
    other = sp.render(sp.Scenario(4.6, sp.still(x=0.3), own_shots=[1.1, 1.7, 2.3, 2.9, 3.5, 4.1]), tmp_path / "s2.mp4")
    settings = _settings(tmp_path)
    result = calibrate({"still": [still_clip], "moving": [other]}, settings)
    save_calibration(result, settings.calibration_path)
    thresholds, active = load_thresholds(settings.calibration_path)
    assert active is False
