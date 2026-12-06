from coach.config import Settings
from coach.video.audio import AudioCluster, find_audio_engagements
from coach.video.frames import contact_sheet, extract_frame, fmt_time, minimap_crop
from coach.video.hud import KillfeedEvent, find_killfeed_events
from coach.video.moments import build_moments
from coach.video.probe import probe_video


def test_probe(synth_video):
    info = probe_video(synth_video)
    assert 59 < info.duration < 61
    assert (info.width, info.height) == (1280, 720)
    assert info.has_audio


def test_audio_finds_gunfire_bursts(synth_video):
    clusters = find_audio_engagements(synth_video)
    starts = sorted(round(c.start) for c in clusters)
    assert starts == [10, 30]
    assert max(c.onsets for c in clusters) >= 5


def test_killfeed_detects_new_entries_only(synth_video):
    s = Settings(_env_file=None)
    events = find_killfeed_events(synth_video, s.killfeed_roi, s.killfeed_ref_roi, 4.0, (1280, 720))
    times = [round(e.time, 1) for e in events]
    # Erscheinen bei 12,5 / 31,5 – das Ausblenden bei 17,5 / 36,5 darf nicht zählen
    assert times == [12.5, 31.5]


def test_build_moments_merges_and_ranks():
    audio = [AudioCluster(10, 11.2, 11.2, 5, 5.0), AudioCluster(30, 30.6, 30.6, 3, 5.0)]
    kills = [KillfeedEvent(12.5, 2.0), KillfeedEvent(31.5, 2.0)]
    moments = build_moments(60, audio, kills, max_moments=10, min_moments=1, max_len=14)
    assert len(moments) == 2
    first = moments[0]
    assert first.start <= 7.5 and first.end >= 12.5
    assert set(first.sources) == {"audio", "killfeed"}
    assert first.killfeed_events == 1
    assert [m.index for m in moments] == [0, 1]


def test_build_moments_caps_length_and_count():
    audio = [AudioCluster(t, t + 1, t + 0.5, 4, 3.0) for t in range(0, 300, 5)]
    moments = build_moments(300, audio, [], max_moments=6, min_moments=1, max_len=10)
    assert len(moments) == 6
    assert all(m.duration <= 10.01 for m in moments)
    assert moments == sorted(moments, key=lambda m: m.start)


def test_build_moments_fills_uniformly_without_signal():
    moments = build_moments(120, [], [], max_moments=10, min_moments=4)
    assert len(moments) == 4
    assert all(m.sources == ["uniform"] for m in moments)
    assert all(0 <= m.start < m.end <= 120 for m in moments)


def test_frames_and_sheets(synth_video):
    img = extract_frame(synth_video, 13.0)
    assert img.shape == (720, 1280, 3)
    sheet = contact_sheet([img] * 5, [fmt_time(t) for t in range(5)])
    assert sheet.shape[1] == 4 * 384 + 3 * 4
    mm = minimap_crop(img, Settings(_env_file=None).minimap_roi)
    assert max(mm.shape[:2]) == 512


def test_fmt_time():
    assert fmt_time(75.25) == "1:15.2"
    assert fmt_time(3725) == "1:02:05.0"
