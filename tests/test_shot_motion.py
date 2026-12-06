import subprocess

import cv2
import numpy as np

from coach.video.probe import probe_video
from coach.video.shot_motion import measure_shot_motion
from tests.conftest import needs_ffmpeg


@needs_ffmpeg
def test_motion_uses_only_frames_before_the_impulse(tmp_path):
    rng = np.random.default_rng(42)
    wall = cv2.GaussianBlur(rng.integers(10, 245, (180, 320), dtype=np.uint8), (3, 3), 0)
    frames = []
    for index in range(75):
        if index < 58:
            frame = np.roll(wall, max(0, index - 29) * 4, axis=1)
            # Unabhängige HUD-Bewegung in der oberen linken Ecke.
            frame[:65, :75] = 100
            frame[43:57, index % 50 : index % 50 + 14] = 235
        else:
            frame = np.full((180, 320), 45, dtype=np.uint8)
        frames.append(frame.tobytes())
    video = tmp_path / "motion.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "rawvideo", "-pixel_format", "gray", "-video_size", "320x180",
            "-framerate", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
        ],
        input=b"".join(frames),
        check=True,
    )
    times = [1.35, 0.02, 1.0, 2.0, 2.35]
    measured = measure_shot_motion(probe_video(video), times)
    assert [sample["time"] for sample in measured] == times
    assert [sample["state"] for sample in measured] == ["high", "unknown", "low", "unknown", "unknown"]
    assert measured[0]["motion"] is not None and measured[0]["motion"] > 0.30
    assert measured[2]["motion"] is not None and measured[2]["motion"] < 0.03
    assert measured[3]["motion"] is None
