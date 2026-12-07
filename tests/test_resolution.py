"""Aufnahmen in anderen Formaten als 16:9 (z.B. 1920×1324) und mit schwarzen Balken."""

import pytest

from coach.config import Settings
from coach.video.audio import analyze_audio
from coach.video.hud_detect import prepare_setup
from coach.video.probe import probe_video
from coach.video.shots import analyze_shots
from tests import synth_pov as sp

FLICKS = [1.0, 1.7, 2.4, 3.1, 3.8, 4.5]
STILL = [6.0, 6.6]
MOVING = [8.0, 8.6]


def _scenario(**kw):
    motion = sp.sequence((0.0, sp.flick_before(FLICKS)), (5.2, sp.still()), (7.2, sp.strafe()))
    return sp.Scenario(9.4, motion, own_shots=FLICKS + STILL + MOVING, enemy_shots=[5.5], **kw)


def _analyze(video):
    info = probe_video(video)
    candidates = analyze_audio(video).shot_candidates(100)
    setup, _ = prepare_setup(info, candidates, Settings(_env_file=None))
    events = {round(e["time"], 1): e for e in analyze_shots(info, candidates, setup).events}
    return setup, events


@pytest.mark.parametrize("hfov", [103.0, 91.6])
def test_1920x1324_keeps_aspect_and_estimates_fov(tmp_path, hfov):
    # 640×442 hat dasselbe Seitenverhältnis wie 1920×1324. Valorant-Sichtfeld bei diesem Format
    # unbekannt → beide Varianten (horizontal fest 103° bzw. vertikal fest ≈ 91,6°) prüfen.
    video = sp.render(_scenario(height=442, hfov=hfov), tmp_path / "tall.mp4")
    setup, events = _analyze(video)
    assert setup.geometry.aspect == pytest.approx(640 / 442, abs=0.01)
    assert setup.geometry.scene_size[1] == pytest.approx(320 * 442 / 640, abs=2)  # nicht auf 16:9 gestaucht
    assert setup.hfov_deg == pytest.approx(hfov, abs=2.5)
    # 91,6° ist Valorants Wert für dieses Format; 103° weicht davon ab und kommt aus dem Video
    assert setup.sources["hfov"] == ("valorant" if hfov < 95 else "video")
    for t in FLICKS:  # Mausdrehung ist keine Bewegung
        assert events[t]["movement"] == "still" and events[t]["flick"], events[t]
    for t in STILL:
        assert events[t]["movement"] == "still", events[t]
    for t in MOVING:
        assert events[t]["movement"] == "moving", events[t]
    assert all(events[t]["own"] for t in FLICKS + STILL + MOVING)
    assert events[5.5]["own"] is False


def test_letterbox_bars_are_cropped(tmp_path):
    video = sp.render(_scenario(frame_height=442), tmp_path / "bars.mp4")  # 16:9-Bild mit Balken oben/unten
    setup, events = _analyze(video)
    x0, y0, x1, y1 = setup.geometry.content
    assert (x0, x1) == (0, 640) and abs(y0 - 41) <= 1 and abs(y1 - 401) <= 1
    assert setup.geometry.aspect == pytest.approx(16 / 9, abs=0.02)
    for t in FLICKS + STILL:
        assert events[t]["movement"] == "still", events[t]
    for t in MOVING:
        assert events[t]["movement"] == "moving", events[t]


def test_16_9_calibration_is_not_used_for_1920x1324(tmp_path):
    # Kalibriert in 16:9, Match in 1920×1324 → Schwellen gelten nicht, Report bleibt experimentell
    from coach.video.metrics import shot_metrics
    from coach.video.shots import CalibrationState, Thresholds

    video = sp.render(_scenario(height=442, hfov=91.6), tmp_path / "tall.mp4")
    info = probe_video(video)
    candidates = analyze_audio(video).shot_candidates(100)
    state = CalibrationState(Thresholds(moving_translation_dps=3.0, still_translation_dps=1.0), True, True,
                             hfov_deg=103.0, aspect=16 / 9)
    metrics = shot_metrics(info, candidates, Settings(data_dir=tmp_path, _env_file=None), state)
    assert not metrics["calibrated"] and not metrics["validated"] and metrics["experimental"]
    assert "neu kalibrieren" in metrics["calibration_note"]
    assert metrics["setup"]["hfov_deg"] == pytest.approx(91.6, abs=2.5)
    assert metrics["moving"] == 2 and metrics["still"] == 8


def test_calibrate_and_validate_in_1920x1324(tmp_path):
    # Der eigentliche Ablauf bei gestreckter Auflösung: Range-Clips im selben Format kalibrieren,
    # mit neuen Clips prüfen, dann ist der Coach für dieses Format freigeschaltet.
    from coach.calibration import calibrate, save_calibration, validate
    from coach.video.shots import load_calibration
    from tests.test_calibration import SHOTS

    def clips(directory, offset):
        shots = [round(s + offset, 2) for s in SHOTS]
        motions = {"still": sp.still(x=offset), "moving": sp.strafe(),
                   "counter_strafe": sp.counter_strafe_before(shots, run=0.3), "flick": sp.flick_before(shots)}
        directory.mkdir()
        return {label: [sp.render(sp.Scenario(shots[-1] + 0.7, fn, own_shots=shots, height=442, hfov=91.6),
                                  directory / f"{label}.mp4")] for label, fn in motions.items()}

    settings = Settings(data_dir=tmp_path / "data", _env_file=None)
    result = calibrate(clips(tmp_path / "a", 0.0), settings)
    assert result["passed"], result["failures"]
    assert result["aspect"] == pytest.approx(640 / 442, abs=0.01) and result["hfov_deg"] == pytest.approx(91.6, abs=2.5)
    save_calibration(result, settings.calibration_path)
    validation = validate(clips(tmp_path / "b", 0.13), settings)
    assert validation["passed"], validation["failures"]
    state = load_calibration(settings.calibration_path)
    assert state.validated and state.for_aspect(640 / 442) is state and not state.for_aspect(16 / 9).calibrated


def test_valorant_fov_rule():
    from coach.video.geometry import valorant_hfov

    assert valorant_hfov(16 / 9) == pytest.approx(103.0)
    assert valorant_hfov(1920 / 1324) == pytest.approx(91.4, abs=0.1)
    assert valorant_hfov(4 / 3) == pytest.approx(86.6, abs=0.1)


@pytest.mark.parametrize("name,expected", [("drehen", "still"), ("flick", "still"), ("laufen", "moving")])
def test_static_arm_does_not_turn_rotation_into_movement(tmp_path, name, expected):
    # Echte Kalibrier-Clips: Bei Mausdrehung war die "Körperbewegung" ≈ 90 % der Drehung, weil Arm
    # und Waffenmodell im Bild stillstehen, während sich die Welt dreht. Im Test: strukturierter Arm
    # außerhalb des automatisch erkannten Waffenbereichs, Format wie 1920×1324.
    shots = [1.0, 1.55, 2.1]
    motion = {"drehen": lambda t: sp.CameraState(yaw_deg=40.0 * t),
              "flick": sp.flick_before(shots), "laufen": sp.strafe()}[name]
    video = sp.render(sp.Scenario(2.8, motion, own_shots=shots, arm=True, height=442, hfov=91.4), tmp_path / "arm.mp4")
    info = probe_video(video)
    candidates = analyze_audio(video).shot_candidates(100)
    setup, _ = prepare_setup(info, candidates, Settings(_env_file=None))
    events = [e for e in analyze_shots(info, candidates, setup).events if e["own"]]
    assert len(events) == len(shots)
    assert [e["movement"] for e in events] == [expected] * len(shots), events


def test_standing_clip_with_moving_bot_masks_nothing_and_stays_still(tmp_path):
    # Steht die Kamera, sieht die ganze Welt "statisch" aus. Würde sie als Overlay ausgeblendet,
    # blieben nur bewegte Range-Bots übrig – deren Bewegung wirkte wie eigene Bewegung.
    shots = [round(1.0 + 0.55 * k, 2) for k in range(8)]
    video = sp.render(sp.Scenario(shots[-1] + 0.7, sp.still(), own_shots=shots, arm=True, bot=True, height=442,
                                  hfov=91.4), tmp_path / "bot.mp4")
    info = probe_video(video)
    candidates = analyze_audio(video).shot_candidates(100)
    setup, _ = prepare_setup(info, candidates, Settings(_env_file=None))
    assert setup.static_mask is None and "static_overlay" not in setup.sources
    events = [e for e in analyze_shots(info, candidates, setup).events if e["own"]]
    assert len(events) == len(shots) and all(e["movement"] == "still" for e in events), events
