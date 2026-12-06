import subprocess

from coach.llm.backend import MockBackend
from coach.pipeline import Analyzer
from tests.conftest import needs_ffmpeg


@needs_ffmpeg
def test_short_video_samples_stay_within_decodable_frames(settings, tmp_path):
    video = tmp_path / "short.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=160x90:r=5:d=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
        ],
        check=True,
    )

    out = tmp_path / "job"
    result = Analyzer(settings, backend=MockBackend(settings)).analyze(video, out)

    assert result["overview"]["is_valorant"]
    last_moment = result["moments"][-1]
    assert last_moment["end"] == result["video"]["duration"]
    assert len(last_moment["frames"]) == settings.frames_per_moment
    last_frame = last_moment["frames"][-1]
    assert last_frame["t"] < last_moment["end"]
    assert (out / "frames" / last_frame["file"]).stat().st_size > 0
