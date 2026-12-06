import json
import subprocess
import sys

import cv2
import pytest

from coach.calibration import CalibrationError, band, best_split, calibrate, format_report, quiet_times
from coach.config import Settings
from coach.video.shots import load_thresholds
from tests import synth_pov as sp

SHOTS = [1.0, 1.6, 2.2, 2.8, 3.4, 4.0]


@pytest.fixture(scope="module")
def range_clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("range")
    motions = {
        "still": sp.still(),
        "moving": sp.strafe(),
        "counter_strafe": sp.counter_strafe_before(SHOTS),
        "flick": sp.flick_before(SHOTS),
    }
    return {label: [sp.render(sp.Scenario(4.6, fn, own_shots=SHOTS), d / f"{label}.mp4")] for label, fn in motions.items()}


def test_best_split_and_band():
    t, acc = best_split([10, 12, 15], [1, 2, 3])
    assert 3 < t < 10 and acc == 1.0
    still_t, moving_t, acc = band([40, 50, 60, 70], [0.5, 1.0, 2.0, 3.0])
    assert acc == 1.0 and still_t < moving_t < 40 and still_t >= 3.0
    # Überlappende Klassen → eine einzige Schwelle
    still_t, moving_t, _ = band([5, 6, 20], [4, 7, 8])
    assert still_t == moving_t
    with pytest.raises(CalibrationError):
        best_split([], [1.0])


def test_quiet_times_keep_distance_from_shots():
    quiet = quiet_times([1.0, 2.0], duration=4.0, count=5)
    assert len(quiet) == 5
    assert all(abs(q - 1.0) >= 0.5 and abs(q - 2.0) >= 0.5 for q in quiet)


def test_calibration_separates_range_clips(range_clips, tmp_path):
    result = calibrate(range_clips, Settings(data_dir=tmp_path, _env_file=None))
    thr = result["thresholds"]
    assert thr["still_translation_dps"] <= thr["moving_translation_dps"] < 40
    assert thr["own_shot_score"] > 1.2
    for label, row in result["report"]["per_label"].items():
        assert row["shots"] == len(SHOTS), label
        assert row["own_detected"] == 1.0, label
        assert row["correct"] == 1.0, label
    assert result["report"]["warnings"] == []
    text = format_report(result)
    assert "Counter-Strafe" in text and "100 %" in text


def test_calibrate_cli_writes_file_used_by_analysis(range_clips, tmp_path):
    out = tmp_path / "calibration.json"
    proc = subprocess.run(
        [sys.executable, "-m", "coach", "calibrate",
         "--still", str(range_clips["still"][0]), "--moving", str(range_clips["moving"][0]),
         "--counter-strafe", str(range_clips["counter_strafe"][0]), "--output", str(out)],
        capture_output=True, text=True, check=True,
    )
    assert "Kalibrierung abgeschlossen" in proc.stdout
    thresholds, calibrated = load_thresholds(out)
    assert calibrated and thresholds.moving_translation_dps == json.loads(out.read_text())["thresholds"]["moving_translation_dps"]


def test_calibration_requires_still_and_moving(range_clips, tmp_path):
    with pytest.raises(CalibrationError, match="--moving"):
        calibrate({"still": range_clips["still"]}, Settings(data_dir=tmp_path, _env_file=None))


def test_hud_check_draws_regions(range_clips, tmp_path):
    out = tmp_path / "check.jpg"
    subprocess.run(
        [sys.executable, "-m", "coach", "hud-check", str(range_clips["still"][0]), "--time", "1.0", "--out", str(out)],
        check=True, capture_output=True,
    )
    img = cv2.imread(str(out))
    assert img is not None and img.shape[:2] == (sp.H, sp.W)
