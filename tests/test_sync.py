"""Ton und Bild sind bei Bildschirmaufnahmen oft um 50–150 ms versetzt."""

import pytest

from coach.config import Settings
from coach.video.audio import analyze_audio
from coach.video.hud_detect import prepare_setup
from coach.video.probe import probe_video
from coach.video.shots import analyze_shots
from tests import synth_pov as sp

SHOTS = [round(1.0 + 0.55 * k, 2) for k in range(10)]


@pytest.mark.parametrize("delay", [0.12, -0.08])
def test_audio_video_offset_is_measured_and_corrected(tmp_path, delay):
    # Counter-Strafe mit Stopp 0,12 s vor dem Schuss, dazu Treffer-Geräusche. Ohne Ausgleich wurde
    # bei 80 ms Versatz kein einziger Schuss über die Munition bestätigt.
    scenario = sp.Scenario(SHOTS[-1] + 0.7, sp.counter_strafe_before(SHOTS, run=0.3), own_shots=SHOTS,
                           enemy_shots=[s + 0.2 for s in SHOTS[::2]], audio_delay=delay)
    video = sp.render(scenario, tmp_path / "sync.mp4")
    info = probe_video(video)
    candidates = analyze_audio(video).shot_candidates(100)
    setup, _ = prepare_setup(info, candidates, Settings(_env_file=None))
    assert setup.sources["ammo"] == "auto"
    analysis = analyze_shots(info, candidates, setup)
    assert analysis.av_offset == pytest.approx(delay, abs=0.02)
    own = [e for e in analysis.events if e["own"]]
    assert len(own) == len(SHOTS)
    # Zeiten sind danach Bildzeiten: Schuss im Video, nicht Geräusch in der Tonspur
    assert [e["time"] for e in own] == pytest.approx(SHOTS, abs=0.03)
    assert all(e["movement"] == "still" for e in own), own


def test_no_correction_when_in_sync(pov_video):
    info = probe_video(pov_video)
    candidates = analyze_audio(pov_video).shot_candidates(100)
    setup, _ = prepare_setup(info, candidates, Settings(_env_file=None))
    assert analyze_shots(info, candidates, setup).av_offset == 0.0
