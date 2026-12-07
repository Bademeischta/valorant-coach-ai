import json
import subprocess
import sys

import cv2
import pytest

from coach.calibration import (
    CalibrationError,
    band,
    best_split,
    calibrate,
    format_report,
    format_validation,
    save_calibration,
    validate,
)
from coach.config import Settings
from coach.video.shots import load_calibration, load_thresholds
from tests import synth_pov as sp

SHOTS = [round(1.0 + 0.55 * k, 2) for k in range(10)]


def _render_set(directory, offset=0.0, audio_delay=0.0):
    """Range-Clips wie aus OBS: Ton leicht versetzt, dazu Treffer-/Bot-Geräusche nach jedem zweiten Schuss."""
    shots = [round(s + offset, 2) for s in SHOTS]
    hits = [round(s + 0.2, 2) for s in shots[::2]]
    motions = {
        "still": sp.still(x=offset),
        "moving": sp.strafe(),
        # Anlauf 0,3 s, Stopp 0,12 s vor dem Schuss – der Anlauf beginnt erst nach dem vorigen Schuss
        "counter_strafe": sp.counter_strafe_before(shots, run=0.3),
        "flick": sp.flick_before(shots),
    }
    return {label: [sp.render(sp.Scenario(shots[-1] + 0.7, fn, own_shots=shots, enemy_shots=hits,
                                          audio_delay=audio_delay), directory / f"{label}.mp4")]
            for label, fn in motions.items()}


@pytest.fixture(scope="module")
def range_clips(tmp_path_factory):
    return _render_set(tmp_path_factory.mktemp("range"), audio_delay=0.07)


@pytest.fixture(scope="module")
def validation_clips(tmp_path_factory):
    # Andere Aufnahmen: andere Schusszeiten, andere Position, anderer Ton-Versatz
    return _render_set(tmp_path_factory.mktemp("range2"), offset=0.13, audio_delay=-0.05)


def _settings(tmp_path):
    return Settings(data_dir=tmp_path / "data", _env_file=None)


def test_best_split_and_band():
    t, acc = best_split([10, 12, 15], [1, 2, 3])
    assert 3 < t < 10 and acc == 1.0
    still_t, moving_t, acc = band([40, 50, 60, 70], [0.5, 1.0, 2.0, 3.0])
    assert acc == 1.0 and still_t < moving_t < 40 and still_t >= 3.0
    still_t, moving_t, _ = band([5, 6, 20], [4, 7, 8])
    assert still_t == moving_t
    with pytest.raises(CalibrationError):
        best_split([], [1.0])


def test_calibration_passes_on_clean_range_clips(range_clips, tmp_path):
    result = calibrate(range_clips, _settings(tmp_path))
    assert result["passed"] is True and result["failures"] == []
    thr = result["thresholds"]
    assert thr["still_translation_dps"] <= thr["moving_translation_dps"] < 40
    for label, row in result["report"]["per_label"].items():
        # Geräusche > Kugeln (Treffer-Sounds), trotzdem 100 %: gemessen wird an den abgegebenen Kugeln
        assert row["sounds"] == len(SHOTS) + 5 and row["bullets"] == len(SHOTS), (label, row)
        assert row["shots"] == len(SHOTS) and row["own_detected"] == 1.0, (label, row)
        assert row["correct"] == 1.0, label
    for clip in result["clips"]:  # 70 ms Ton-Versatz erkannt und ausgeglichen
        assert clip["ammo"]["av_offset_ms"] == pytest.approx(70, abs=20), clip
    assert result["hfov_deg"] == pytest.approx(103, abs=0.1)  # Valorant bei 16:9
    assert result["aspect"] == pytest.approx(16 / 9, abs=0.01)  # gilt nur für Videos im selben Format
    assert "BESTANDEN" in format_report(result)


def test_calibration_is_active_but_not_validated_until_checked(range_clips, validation_clips, tmp_path):
    settings = _settings(tmp_path)
    save_calibration(calibrate(range_clips, settings), settings.calibration_path)
    state = load_calibration(settings.calibration_path)
    assert state.calibrated and not state.validated and "separaten" in state.reason

    # Prüfung mit denselben Clips ist nicht erlaubt …
    with pytest.raises(CalibrationError, match="schon zum Kalibrieren"):
        validate(range_clips, settings)
    # … mit neuen Aufnahmen schon
    validation = validate(validation_clips, settings)
    assert validation["passed"], validation["failures"]
    assert "BESTANDEN" in format_validation(validation)
    state = load_calibration(settings.calibration_path)
    assert state.calibrated and state.validated and state.reason is None


def test_failed_validation_keeps_verdicts_locked(range_clips, tmp_path):
    settings = _settings(tmp_path)
    save_calibration(calibrate(range_clips, settings), settings.calibration_path)
    # "Laufend" ist in Wahrheit ein Stand-Clip → Prüfung fällt durch
    wrong = {"still": [sp.render(sp.Scenario(6.6, sp.still(x=0.2), own_shots=SHOTS), tmp_path / "a.mp4")],
             "moving": [sp.render(sp.Scenario(6.6, sp.still(x=0.4), own_shots=SHOTS), tmp_path / "b.mp4")]}
    validation = validate(wrong, settings)
    assert not validation["passed"] and any("Im Laufen" in f for f in validation["failures"])
    state = load_calibration(settings.calibration_path)
    assert state.calibrated and not state.validated


def test_old_calibration_files_are_ignored(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"version": 1, "thresholds": {"moving_translation_dps": 99}}), encoding="utf-8")
    state = load_calibration(path)
    assert not state.calibrated and "älteren Version" in state.reason
    assert load_thresholds(path) == (load_thresholds(tmp_path / "missing.json")[0], False)


def test_calibrate_cli_writes_file_used_by_analysis(range_clips, tmp_path):
    out = tmp_path / "calibration.json"
    proc = subprocess.run(
        [sys.executable, "-m", "coach", "calibrate",
         "--still", str(range_clips["still"][0]), "--moving", str(range_clips["moving"][0]),
         "--counter-strafe", str(range_clips["counter_strafe"][0]), "--output", str(out)],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "BESTANDEN" in proc.stdout
    thresholds, active = load_thresholds(out)
    assert active and thresholds.moving_translation_dps == json.loads(out.read_text())["thresholds"]["moving_translation_dps"]


def test_calibration_requires_still_and_moving(range_clips, tmp_path):
    with pytest.raises(CalibrationError, match="--moving"):
        calibrate({"still": range_clips["still"]}, _settings(tmp_path))


def test_hud_check_draws_regions_and_reads_ammo(range_clips, tmp_path):
    out = tmp_path / "check.jpg"
    proc = subprocess.run(
        [sys.executable, "-m", "coach", "hud-check", str(range_clips["still"][0]), "--time", "1.2", "--out", str(out)],
        check=True, capture_output=True, text=True,
    )
    img = cv2.imread(str(out))
    assert img is not None and img.shape[:2] == (sp.H, sp.W)
    assert "Munitionsanzeige: auto" in proc.stdout
    expected = sp.Scenario(SHOTS[-1] + 0.7, sp.still(), own_shots=SHOTS).ammo_at(1.2)
    assert f"Munition bei 1.2 s gelesen: {expected}" in proc.stdout


def test_failure_messages_name_the_ammo_problem():
    from coach.calibration import _evaluate
    from coach.video.shots import Thresholds

    shots = [{"own": False, "translation_dps": 1.0, "viewmodel": None}] * 12
    _, failures = _evaluate({"still": shots}, Thresholds(), "ammo", {"still": {"bullets": 0, "readable": 0.0}})
    assert any("nicht gelesen" in f and "hud-check" in f for f in failures)
    _, failures = _evaluate({"still": shots}, Thresholds(), "ammo", {"still": {"bullets": 0, "readable": 0.95}})
    assert any("Unendliche Munition" in f for f in failures)
    half = [{"own": True, "translation_dps": 1.0, "viewmodel": None}] * 5 + shots
    _, failures = _evaluate({"still": half}, Thresholds(), "ammo", {"still": {"bullets": 10, "readable": 1.0}})
    assert any("50.0% der abgegebenen Kugeln" in f for f in failures)


def test_rotation_leak_is_learned_from_fast_flicks():
    # Echte Flicks (150–600 °/s) erzeugen durch kleine Sichtfeld-/Verfolgungsfehler scheinbare
    # Parallaxe proportional zur Drehung – ohne Ausgleich überlappen sie mit Laufen.
    import numpy as np

    from coach.calibration import fit_rotation_leak
    from coach.video.shots import Thresholds, classify_movement

    rng = np.random.default_rng(0)
    moving = [{"translation_dps": float(v), "rotation_dps": 20.0} for v in rng.uniform(12, 40, 40)]
    still = [{"translation_dps": float(v), "rotation_dps": 5.0} for v in rng.uniform(0, 3, 40)]
    flicks = [{"translation_dps": 0.04 * r + n, "rotation_dps": r}
              for r, n in zip(rng.uniform(150, 600, 40).tolist(), rng.uniform(0, 2, 40).tolist(), strict=True)]
    assert band([e["translation_dps"] for e in moving], [e["translation_dps"] for e in still + flicks])[2] < 0.9
    leak, (still_t, moving_t, acc) = fit_rotation_leak(moving, still + flicks)
    assert 0 < leak <= 0.05 and acc >= 0.98
    thr = Thresholds(moving_translation_dps=moving_t, still_translation_dps=still_t, rotation_leak=leak)
    assert classify_movement(15.0, None, thr, rotation_dps=500.0) != "moving"   # schneller Flick
    assert classify_movement(15.0, None, thr, rotation_dps=10.0) == "moving"    # Laufen
    # Ohne Flicks im Datensatz gibt es keinen Grund für einen Ausgleich
    assert fit_rotation_leak(moving, still)[0] == 0.0


def test_only_first_shots_of_a_salvo_are_judged():
    # Echte Counter-Strafe-Clips: Der 1. Schuss jeder Salve ist ruhig, Schuss 2 und 3 zeigen durch
    # Rückstoß (Kamera-Kick) 3–6 °/s scheinbare Bewegung. Bewertet wird nur der erste Schuss.
    from coach.calibration import _evaluate
    from coach.video.shots import Thresholds, mark_follow_ups

    events = []
    for start in [1.0, 2.5, 4.0, 5.5, 7.0, 8.5, 10.0, 11.5, 13.0]:
        events += [{"time": start, "own": True, "translation_dps": 0.3, "rotation_dps": 0.5, "viewmodel": None},
                   {"time": start + 0.1, "own": True, "translation_dps": 5.0, "rotation_dps": 7.5, "viewmodel": None},
                   {"time": start + 0.2, "own": True, "translation_dps": 4.0, "rotation_dps": 7.0, "viewmodel": None}]
    mark_follow_ups(events)
    assert sum(not e["follow_up"] for e in events) == 9
    thr = Thresholds(moving_translation_dps=2.8, still_translation_dps=1.8)
    per, failures = _evaluate({"counter_strafe": events}, thr, "ammo",
                              {"counter_strafe": {"bullets": len(events), "readable": 1.0}})
    row = per["counter_strafe"]
    assert row["shots"] == 27 and row["first_shots"] == 9 and row["own_detected"] == 1.0
    assert row["still"] == 9 and row["moving"] == 0 and row["correct"] == 1.0 and failures == []


def test_sloppy_counter_strafes_are_a_result_not_a_failure():
    # Echte Clips: Stehen/Flick nie über ~2,3 °/s, beim Counter-Strafe aber oft 3–10 °/s – der Spieler
    # hat noch nicht ganz gestoppt. Das ist sein Ergebnis, kein Messfehler.
    from coach.calibration import _evaluate, skill_line
    from coach.video.shots import Thresholds

    def shots(values):
        return [{"time": 1.0 + i, "own": True, "follow_up": False, "translation_dps": v, "rotation_dps": 1.0,
                 "viewmodel": None} for i, v in enumerate(values)]

    by_label = {"still": shots([0.0, 0.3, 1.1, 0.0, 2.0, 0.5, 0.0, 1.7, 0.2, 0.0]),
                "moving": shots([15.0, 30.0, 8.0, 22.0, 47.0, 11.0, 6.6, 19.0, 28.0, 12.0]),
                "counter_strafe": shots([5.1, 0.4, 9.6, 2.4, 6.0, 0.0, 4.7, 8.2, 1.0, 5.5]),
                "flick": shots([0.8, 1.2, 0.0, 2.3, 0.5, 1.7, 0.9, 0.0, 1.1, 0.4])}
    ammo = {label: {"bullets": 10, "readable": 1.0} for label in by_label}
    thr = Thresholds(moving_translation_dps=3.8, still_translation_dps=2.5)
    per, failures = _evaluate(by_label, thr, "ammo", ammo)
    assert failures == []
    assert per["counter_strafe"]["skill"] and per["counter_strafe"]["moving"] == 6
    assert "4 von 10 ersten Schüssen im Stillstand" in skill_line(per)
