from coach.video.audio import analyze_audio_engagements


def test_audio_candidates_include_salvos_without_isolated_transients(synth_video):
    clusters, candidates = analyze_audio_engagements(synth_video)

    assert [round(cluster.start) for cluster in clusters] == [10, 30]
    assert candidates == sorted(candidates)
    assert candidates[0] == clusters[0].start
    assert candidates[-1] == clusters[-1].end
    assert len(candidates) == sum(cluster.onsets for cluster in clusters)
    assert all(any(cluster.start <= time <= cluster.end for cluster in clusters) for time in candidates)
