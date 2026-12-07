import json
import os
import subprocess
import sys
import time

import numpy as np
from fastapi.testclient import TestClient

from coach.api import create_app
from coach.config import Settings
from coach.local_model import LocalModel, SAMPLE_COUNT
from coach.pipeline import Analyzer
from coach.video.frames import encode_jpeg
from coach.video.probe import probe_video


def test_train_and_coach_through_upload(synth_video, tmp_path):
    settings = Settings(data_dir=tmp_path / "data", _env_file=None)
    moments = Analyzer(settings).detect_moments(probe_video(synth_video))
    reference = {
        "video": os.path.relpath(synth_video, tmp_path),
        "start": moments[0].start,
        "end": moments[0].end,
        "source": "Synthetische Test-POV",
        "analysis": {
            "title": "Deckung nach dem Peek", "situation_type": "opening_duel",
            "outcome": "unclear", "side": "unknown", "pov_is_player": True,
            "what_happened": "Testszene mit einer Bewegung.",
            "ratings": [], "good_points": ["Winkel einzeln nehmen."],
            "mistakes": [{
                "description": "Bleibt nach dem Peek offen.", "category": "positioning",
                "severity": "medium", "fix": "Nach dem Peek zurück in Deckung.", "frame_index": 3,
                "why_it_matters": "Ein zweiter Winkel bleibt offen.",
                "drill": {"name": "Peek und Rückzug", "where": "Custom", "duration_min": 5,
                          "focus": "positioning", "instructions": "Peek und geh zurück in Deckung."},
            }],
            "pro_comparison": "Rückzug direkt nach Kontakt.",
            "key_frame_index": 3, "confidence": "high", "tags": [],
        },
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([reference]), encoding="utf-8")

    with TestClient(create_app(settings)) as client:
        assert client.get("/api/config").json()["has_model"] is False
        with synth_video.open("rb") as video:
            upload = client.post("/api/analyses", files={"file": ("sample.mp4", video, "video/mp4")})
        assert upload.status_code == 201, upload.text
        job_path = f"/api/analyses/{upload.json()['id']}"

        def finished_result():
            deadline = time.monotonic() + 40
            while time.monotonic() < deadline:
                data = client.get(job_path).json()
                if data["job"]["status"] in {"done", "error"}:
                    assert data["job"]["status"] == "done", data["job"].get("error")
                    return data["result"]
                time.sleep(0.1)
            raise AssertionError("Lokale Analyse wurde nicht fertig.")

        baseline = finished_result()
        assert baseline["backend"] == "local"
        assert baseline["model"] is None
        assert baseline["moments"][0]["analysis"] is None
        metrics = baseline["metrics"]["shots"]
        # Das Testvideo hat Schussgeräusche, aber keine Munitionsanzeige → nichts wird als eigener Schuss gezählt
        assert metrics["candidates"] >= 4
        assert metrics["status"] == "ammo_unreadable" and metrics["own_shots"] == 0
        assert metrics["other_sounds"] + metrics["unverified"] == metrics["candidates"]

        subprocess.run(
            [sys.executable, "-m", "coach", "train", str(manifest), "--output", str(settings.local_model_path)],
            check=True,
        )
        assert client.get("/api/config").json()["has_model"] is True

        model = LocalModel.load(settings.local_model_path)
        white_frame = encode_jpeg(np.full((54, 96, 3), 255, dtype=np.uint8))
        assert model.predict([white_frame] * SAMPLE_COUNT) is None

        assert client.post(f"{job_path}/retry").status_code == 200
        result = finished_result()
        first = result["moments"][0]
        assert first["analysis"] is None
        assert first["model_match"]["source"] == reference["source"]
        assert first["model_match"]["reference"]["title"] == reference["analysis"]["title"]
        assert result["metrics"]["shots"] == metrics
        assert result["report"]["overall_score"] is None
        assert result["report"]["weaknesses"] == []
        assert result["report"]["training_plan"] == []
        markdown = client.get(f"{job_path}/report.md").text
        assert "Schüsse in Bewegung" in markdown and reference["source"] in markdown
