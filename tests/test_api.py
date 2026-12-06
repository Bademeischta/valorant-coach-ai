import time

import pytest
from fastapi.testclient import TestClient

from coach.api import create_app


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


def _wait(client, url, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(url).json()
        job = job.get("job", job)
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.2)
    raise AssertionError("Job wurde nicht fertig")


def test_config(client):
    cfg = client.get("/api/config").json()
    assert cfg["backend"] == "mock"
    assert "Ascent" in cfg["maps"] and "Jett" in cfg["agents"]
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_upload_analyze_and_fetch(client, synth_video):
    with open(synth_video, "rb") as f:
        r = client.post("/api/analyses", files={"file": ("match.mp4", f, "video/mp4")},
                        data={"map": "Ascent", "agent": "Jett", "tone": "konstruktiv"})
    assert r.status_code == 201, r.text
    job_id = r.json()["id"]
    job = _wait(client, f"/api/analyses/{job_id}")
    assert job["status"] == "done", job.get("error")
    assert job["summary"]["map"] == "Ascent"

    data = client.get(f"/api/analyses/{job_id}").json()
    frame = data["result"]["moments"][0]["frames"][0]["file"]
    assert client.get(f"/api/analyses/{job_id}/frames/{frame}").headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/analyses/{job_id}/frames/..%2Fjob.json").status_code in (400, 404)
    assert client.get(f"/api/analyses/{job_id}/frames/job.json").status_code == 400
    video = client.get(f"/api/analyses/{job_id}/video", headers={"Range": "bytes=0-99"})
    assert video.status_code == 206
    md = client.get(f"/api/analyses/{job_id}/report.md")
    assert md.status_code == 200 and "Woran du arbeiten musst" in md.text
    assert [j["id"] for j in client.get("/api/analyses").json()] == [job_id]

    assert client.post(f"/api/analyses/{job_id}/retry").status_code == 200
    _wait(client, f"/api/analyses/{job_id}")
    assert client.delete(f"/api/analyses/{job_id}").status_code == 204
    assert client.get(f"/api/analyses/{job_id}").status_code == 404


def test_rejects_bad_uploads(client):
    r = client.post("/api/analyses", files={"file": ("evil.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 400
    r = client.post("/api/analyses", files={"file": ("empty.mp4", b"", "video/mp4")})
    assert r.status_code == 400
    assert client.get("/api/analyses").json() == []
    assert client.get("/api/analyses/not-an-id").status_code == 404


def test_broken_video_reports_error(client):
    r = client.post("/api/analyses", files={"file": ("broken.mp4", b"not a video at all", "video/mp4")})
    job = _wait(client, f"/api/analyses/{r.json()['id']}")
    assert job["status"] == "error" and job["error"]


def test_pro_ingest_api(client, synth_video):
    with open(synth_video, "rb") as f:
        r = client.post("/api/pro/ingest", files={"file": ("pro.mp4", f, "video/mp4")},
                        data={"player": "ProX", "map": "Ascent", "agent": "Jett", "max_moments": "2"})
    assert r.status_code == 201, r.text
    job = _wait(client, f"/api/pro/jobs/{r.json()['id']}")
    assert job["status"] == "done", job.get("error")
    refs = client.get("/api/pro/refs").json()
    assert refs and refs[0]["meta"]["player"] == "ProX"
    assert client.get(f"/api/pro/refs/{refs[0]['id']}/frame").status_code == 200
    assert client.delete(f"/api/pro/refs/{refs[0]['id']}").status_code == 204
