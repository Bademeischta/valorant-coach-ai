"""Tests für HUD-Erkennung, Bewegungsrichtung, Schussarten, Verlauf und Kalibrierung per API."""

import time

import pytest
from fastapi.testclient import TestClient

from coach.api import create_app
from coach.config import Settings
from coach.local_coaching import progress_note, summarize
from coach.video.audio import analyze_audio
from coach.video.metrics import group_shots, shot_metrics
from coach.video.probe import probe_video
from coach.video.shots import Thresholds
from tests import synth_pov as sp
from tests.conftest import shot_events


def _settings(tmp_path, **kw):
    return Settings(data_dir=tmp_path / "data", llm_concurrency=2, _env_file=None, **kw)


def _event(video, shot):
    return shot_events(video, [shot])[0]


# ------------------------------------------------------------------ Richtung
@pytest.mark.parametrize("name,motion,shot,expected", [
    ("seitlich", sp.strafe(), 1.3, "lateral"),
    ("vorwärts", lambda t: sp.CameraState(0, 0, 5.4 * (t - 1.3) - 2.0, True), 1.3, "forward"),
    ("diagonal", lambda t: sp.CameraState(0, 3.8 * t, 3.8 * (t - 1.3) - 2.0, True), 1.3, "diagonal"),
    ("Sprung", sp.jump(1.1), 1.2, "vertical"),
    ("Laufen + Maus", lambda t: sp.CameraState(60 * (t - 1), 5.4 * t, 0, True), 1.3, "lateral"),
])
def test_movement_direction(tmp_path, name, motion, shot, expected):
    video = sp.render(sp.Scenario(2.0, motion, own_shots=[shot]), tmp_path / "v.mp4")
    event = _event(video, shot)
    assert event["movement"] == "moving", name
    assert event["direction"] == expected, (name, event)


def test_no_direction_when_standing(tmp_path):
    video = sp.render(sp.Scenario(2.0, sp.still(), own_shots=[1.3]), tmp_path / "v.mp4")
    event = _event(video, 1.3)
    assert event["movement"] == "still" and event["direction"] is None


# ------------------------------------------------------------- HUD-Erkennung
@pytest.fixture(scope="module")
def lefty_video(tmp_path_factory):
    own = [1.0, 1.6, 2.4, 3.0, 3.7, 4.5, 5.2, 6.0, 6.6, 7.3]
    motion = sp.sequence((0, sp.still()), (2.2, sp.strafe()), (4.2, sp.flick_before([4.5, 5.2])), (5.4, sp.still()))
    scenario = sp.Scenario(8.0, motion, own_shots=own, enemy_shots=[2.0, 4.0, 5.6, 7.0], gun_side="left")
    return sp.render(scenario, tmp_path_factory.mktemp("lefty") / "lefty.mp4"), own


def test_left_handed_weapon_is_found_and_own_shots_come_from_ammo(lefty_video, tmp_path):
    video, own = lefty_video
    info = probe_video(video)
    candidates = analyze_audio(video).shot_candidates(100)

    # Eigene Schüsse hängen nur an der Munition – auch mit falschem Waffenkasten werden sie gefunden
    fixed = shot_metrics(info, candidates, _settings(tmp_path, auto_hud=False))
    assert fixed["own_shots"] == len(own) and fixed["setup"]["sources"]["weapon"] == "config"

    preview = tmp_path / "hud.jpg"
    auto = shot_metrics(info, candidates, _settings(tmp_path), thumbnail_dir=tmp_path / "thumbs", hud_preview=preview)
    assert auto["setup"]["sources"]["weapon"] == "auto"
    x0, _, x1, _ = auto["setup"]["weapon_roi"]
    assert x1 < 0.5  # Waffe links erkannt
    assert auto["own_shots"] == len(own) and auto["other_sounds"] == 4
    assert auto["setup"]["preview"] == "hud.jpg" and preview.stat().st_size > 0
    thumbs = [e["thumb"] for e in auto["events"] if e.get("thumb")]
    assert thumbs and all((tmp_path / "thumbs" / t).is_file() for t in thumbs)


# ------------------------------------------------------------- Schussarten
def test_group_shots_only_uses_confirmed_shots():
    def ev(t, own):
        return {"time": t, "own": own, "movement": "still", "flick": False}

    events = [ev(1.0, True), ev(1.1, False), ev(1.2, True), ev(1.32, None), ev(3.0, True),
              ev(5.0, True), ev(5.1, True), ev(5.2, True), ev(5.3, True), ev(5.4, True), ev(7.0, False)]
    own = group_shots(events)
    # Abgelehnte/unbestätigte Geräusche werden nicht nachträglich zu eigenen Schüssen
    assert [e["time"] for e in own] == [1.0, 1.2, 3.0, 5.0, 5.1, 5.2, 5.3, 5.4]
    assert [e["shot_type"] for e in own] == ["burst"] * 2 + ["tap"] + ["spray"] * 5
    assert [e["first"] for e in own] == [True, False, True, True, False, False, False, False]


@pytest.mark.parametrize("thresholds", [Thresholds(), Thresholds(moving_bob=0.15, still_bob=0.05)])
def test_spray_while_standing_counts_all_bullets(tmp_path, thresholds):
    spray = [round(1.0 + 0.1 * k, 2) for k in range(7)]
    video = sp.render(sp.Scenario(2.4, sp.still(), own_shots=spray, start_ammo=30), tmp_path / "spray.mp4")
    m = shot_metrics(probe_video(video), analyze_audio(video).shot_candidates(100), _settings(tmp_path), thresholds)
    assert m["own_shots"] == len(spray)
    assert m["shot_groups"] == {"tap": 0, "burst": 0, "spray": 1}
    # Rückstoß der vorigen Kugel lässt die Waffe wackeln – das darf nicht als Laufen zählen
    assert m["moving"] == 0 and m["first_measured"] == 1


def test_spray_while_strafing_counts_as_moving(tmp_path):
    spray = [round(1.0 + 0.1 * k, 2) for k in range(5)]
    video = sp.render(sp.Scenario(2.0, sp.strafe(), own_shots=spray, start_ammo=30), tmp_path / "spray.mp4")
    m = shot_metrics(probe_video(video), analyze_audio(video).shot_candidates(100), _settings(tmp_path),
                     Thresholds(moving_bob=0.15, still_bob=0.05))
    assert m["own_shots"] == len(spray) and m["sprays_started_moving"] == 1
    assert m["moving"] >= len(spray) - 1


# ------------------------------------------------------------------ Coaching
def _metrics(**kw):
    base = {"status": "ok", "calibrated": True, "candidates": 20, "own_shots": 12, "other_sounds": 8, "unverified": 0,
            "measured": 12, "moving": 6, "still": 6, "unclear": 0, "moving_ratio": 0.5, "flicks": 0,
            "first_measured": 8, "first_moving": 4, "first_moving_ratio": 0.5,
            "validated": True,
            "directions": {"lateral": 1, "forward": 3, "vertical": 2, "diagonal": 0, "unknown": 0},
            "shot_groups": {"tap": 6, "burst": 1, "spray": 1}, "sprays_started_moving": 2, "events": []}
    return {**base, **kw}


def test_coaching_mentions_direction_jumps_and_sprays():
    report = summarize(_metrics(), [])
    titles = [w.title for w in report.weaknesses]
    assert titles == ["Schüsse in Bewegung", "Schüsse im Sprung"]
    assert "S antippen" in report.weaknesses[0].fix  # vor allem vorwärts
    assert "Salven" in report.summary and "im Sprung" in report.summary
    assert "Erster Schuss" not in report.summary and "ersten Schuss" in report.summary


def test_progress_note_compares_with_last_analysis():
    history = [{"date": "01.12.2026", "moving_ratio": 0.45, "measured": 20, "calibrated": True},
               {"date": "03.12.2026", "moving_ratio": 0.38, "measured": 15, "calibrated": True}]
    note = progress_note(_metrics(moving_ratio=0.22), history)
    assert "03.12.2026" in note and "16 Prozentpunkte besser" in note and "45 % → 38 % → 22 %" in note
    assert progress_note(_metrics(moving_ratio=0.5), history).count("schlechter") == 1
    assert progress_note(_metrics(), []) == ""
    assert summarize(_metrics(moving_ratio=0.22), [], history).progress_note == note


# ----------------------------------------------------- API: Verlauf + Kalibrierung
def _wait(client, url, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        data = client.get(url).json()
        job = data.get("job", data)
        if job["status"] in ("done", "error"):
            return data
        time.sleep(0.2)
    raise AssertionError("Job wurde nicht fertig")


def test_calibration_validation_and_progress_via_api(tmp_path, pov_video):
    settings = _settings(tmp_path)
    shots = [round(1.0 + 0.55 * k, 2) for k in range(10)]
    later = [round(s + 0.13, 2) for s in shots]

    def clip(name, motion, times):
        return sp.render(sp.Scenario(times[-1] + 0.7, motion, own_shots=times), tmp_path / name)

    calibration_clips = {"still": clip("still.mp4", sp.still(), shots), "moving": clip("moving.mp4", sp.strafe(), shots)}
    validation_clips = {"still": clip("still2.mp4", sp.still(x=0.2), later), "moving": clip("moving2.mp4", sp.strafe(), later)}

    def files(clips):
        return [(label, (path.name, path.read_bytes(), "video/mp4")) for label, path in clips.items()]

    with TestClient(create_app(settings)) as client:
        state = client.get("/api/calibration").json()
        assert state["calibrated"] is False and state["validated"] is False and state["result"] is None
        assert client.post("/api/calibration", files=[("still", ("s.mp4", b"x", "video/mp4"))]).status_code == 400
        assert client.post("/api/calibration/validate", files=files(validation_clips)).status_code == 409

        job = client.post("/api/calibration", files=files(calibration_clips)).json()
        data = _wait(client, f"/api/calibration/jobs/{job['id']}")
        assert data["job"]["status"] == "done", data["job"].get("error")
        assert data["result"]["passed"] is True, data["result"]["failures"]
        assert not list(settings.jobs_dir.glob(f"{job['id']}/*.mp4"))  # Clips gelöscht
        cal = client.get("/api/calibration").json()
        assert cal["calibrated"] and not cal["validated"]
        assert client.get("/api/config").json()["calibration_validated"] is False

        check = client.post("/api/calibration/validate", files=files(validation_clips)).json()
        data = _wait(client, f"/api/calibration/jobs/{check['id']}")
        assert data["job"]["status"] == "done", data["job"].get("error")
        assert data["result"]["passed"] is True, data["result"]["failures"]
        assert client.get("/api/calibration").json()["validated"] is True
        assert client.get("/api/config").json()["calibration_validated"] is True

        # Zwei Analysen → Verlauf, Vorschaubilder und HUD-Bild abrufbar
        ids = []
        for _ in range(2):
            with pov_video.open("rb") as f:
                ids.append(client.post("/api/analyses", files={"file": ("pov.mp4", f, "video/mp4")}).json()["id"])
            result = _wait(client, f"/api/analyses/{ids[-1]}")["result"]
        shots_metric = result["metrics"]["shots"]
        assert shots_metric["validated"] is True and shots_metric["experimental"] is False
        thumb = next(e["thumb"] for e in shots_metric["events"] if e.get("thumb"))
        assert client.get(f"/api/analyses/{ids[-1]}/frames/{thumb}").status_code == 200
        assert client.get(f"/api/analyses/{ids[-1]}/frames/hud.jpg").status_code == 200
        history = client.get("/api/progress").json()
        assert [h["id"] for h in history] == ids
        assert all(h["moving_ratio"] is not None and h["validated"] for h in history)
        assert "Letzte Analyse" in result["report"]["progress_note"]

        assert client.delete("/api/calibration").status_code == 204
        assert client.get("/api/calibration").json()["calibrated"] is False


def test_follow_up_shots_need_clear_motion_to_count_as_moving():
    from coach.video.metrics import settle_after_recoil

    thr = Thresholds(moving_translation_dps=3.0, still_translation_dps=2.0)
    shots = [
        {"time": 1.0, "own": True, "movement": "still", "translation_dps": 0.5, "rotation_dps": 0.0, "viewmodel": 0.01},
        # Folgeschuss: 5 °/s reicht bei Rückstoß nicht für "bewegt" (nötig max(2×3, 3+3) = 6)
        {"time": 1.1, "own": True, "movement": "moving", "translation_dps": 5.0, "rotation_dps": 7.0, "viewmodel": 4.0,
         "direction": "lateral"},
        {"time": 1.2, "own": True, "movement": "moving", "translation_dps": 20.0, "rotation_dps": 7.0, "viewmodel": 4.0,
         "direction": "lateral"},
        # Neuer Einzelschuss 0,6 s später: normale Schwellen
        {"time": 1.8, "own": True, "movement": "moving", "translation_dps": 5.0, "rotation_dps": 0.0, "viewmodel": 0.2,
         "direction": "lateral"},
    ]
    settle_after_recoil(shots, thr)
    assert [e["movement"] for e in shots] == ["still", "unclear", "moving", "moving"]
    assert [e["follow_up"] for e in shots] == [False, True, True, False]
    assert shots[1]["direction"] is None
