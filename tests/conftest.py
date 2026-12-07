import shutil
import subprocess
from pathlib import Path

import pytest

from coach.config import Settings

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg nicht installiert")

# Synthetisches "Gameplay": Schuss-Salven bei 10 s und 30 s (+ Einzelschuss bei 45 s),
# Killfeed-Einträge (farbige Balken oben rechts) erscheinen bei 12,5 s und 31,5 s.
VIDEO_FILTER = (
    "color=c=0x334455:s=1280x720:d=60:r=30,"
    "drawbox=x=iw*0.75:y=ih*0.09:w=iw*0.22:h=ih*0.035:color=red@1:t=fill:enable='between(t,12.5,17.5)',"
    "drawbox=x=iw*0.75:y=ih*0.14:w=iw*0.22:h=ih*0.035:color=green@1:t=fill:enable='between(t,31.5,36.5)',"
    "drawbox=x=iw*0.02:y=ih*0.03:w=iw*0.2:h=ih*0.35:color=white@0.5:t=4"
)
AUDIO_EXPR = (
    "aevalsrc='0.01*(random(0)-0.5) + (between(t,10,11.5)*lt(mod(t-10,0.3),0.012)"
    " + between(t,30,30.9)*lt(mod(t-30,0.3),0.012) + between(t,45,45.012))*0.9*(random(1)-0.5)':s=44100:d=60"
)


@pytest.fixture(scope="session")
def synth_video(tmp_path_factory) -> Path:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg nicht installiert")
    out = tmp_path_factory.mktemp("video") / "synth.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", VIDEO_FILTER, "-f", "lavfi", "-i", AUDIO_EXPR,
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(out)],
        check=True,
    )
    return out


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(llm_backend="mock", data_dir=tmp_path / "data", llm_concurrency=2, _env_file=None)


@pytest.fixture(scope="session")
def pov_video(tmp_path_factory) -> Path:
    """Gerenderte Ego-Perspektive mit bekannten Schüssen (siehe POV_SHOTS)."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg nicht installiert")
    from tests import synth_pov as sp

    s = POV_SHOTS
    motion = sp.sequence(
        (0.0, sp.still()),
        (2.2, sp.strafe()),
        (4.2, sp.flick_before(s["flick"])),
        (5.4, sp.counter_strafe_before(s["counter_strafe"])),
        (6.6, sp.still()),
    )
    own = s["still"] + s["moving"] + s["flick"] + s["counter_strafe"]
    scenario = sp.Scenario(8.0, motion, own_shots=own, enemy_shots=s["enemy"])
    return sp.render(scenario, tmp_path_factory.mktemp("pov") / "pov.mp4")


POV_SHOTS = {
    "still": [1.0, 1.6],
    "moving": [3.0, 3.6],
    "flick": [5.0],
    "counter_strafe": [6.2],
    "enemy": [7.2],
}


def shot_events(video, times, settings=None, thresholds=None):
    """Hilfsfunktion: Vorbereitung + Schussanalyse für einzelne Zeitpunkte."""
    from coach.video.hud_detect import prepare_setup
    from coach.video.probe import probe_video
    from coach.video.shots import analyze_shots

    settings = settings or Settings(_env_file=None)
    info = probe_video(video)
    setup, _ = prepare_setup(info, list(times), settings)
    return analyze_shots(info, list(times), setup, thresholds).events
