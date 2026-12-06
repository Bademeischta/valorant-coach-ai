"""Fusion der Signale (Audio + Killfeed) zu Schlüsselmomenten."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from coach.video.audio import AudioCluster
from coach.video.hud import KillfeedEvent

PRE_FIGHT = 2.5     # s vor dem ersten Schuss (Anlauf, Crosshair-Placement vor dem Peek)
POST_FIGHT = 1.5
PRE_KILL = 5.0      # Killfeed erscheint nach dem Kill → Duell liegt davor
POST_KILL = 1.5


@dataclass
class Moment:
    index: int
    start: float
    end: float
    peak: float
    score: float
    sources: list[str] = field(default_factory=list)
    killfeed_events: int = 0
    audio_onsets: int = 0

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Window:
    start: float
    end: float
    peak: float
    peak_weight: float
    audio: float = 0.0
    kills: int = 0
    onsets: int = 0
    sources: set[str] = field(default_factory=set)


def _candidates(
    audio_clusters: list[AudioCluster], kf_events: list[KillfeedEvent]
) -> list[_Window]:
    wins: list[_Window] = []
    scores = [c.score for c in audio_clusters]
    norm = float(np.median(scores)) if scores else 1.0
    norm = norm if norm > 0 else 1.0
    for c in audio_clusters:
        s = min(c.score / norm, 3.0)
        wins.append(
            _Window(c.start - PRE_FIGHT, c.end + POST_FIGHT, c.peak, s, audio=s, onsets=c.onsets, sources={"audio"})
        )
    for e in kf_events:
        wins.append(
            _Window(e.time - PRE_KILL, e.time + POST_KILL, e.time - 0.75, 2.0 + e.strength, kills=1, sources={"killfeed"})
        )
    return sorted(wins, key=lambda w: w.start)


def _merge(wins: list[_Window], max_len: float) -> list[_Window]:
    merged: list[_Window] = []
    for w in wins:
        if merged:
            last = merged[-1]
            overlaps = w.start <= last.end + 1.0
            if overlaps and max(last.end, w.end) - last.start <= max_len:
                last.end = max(last.end, w.end)
                if w.peak_weight > last.peak_weight:
                    last.peak, last.peak_weight = w.peak, w.peak_weight
                last.audio += w.audio
                last.kills += w.kills
                last.onsets += w.onsets
                last.sources |= w.sources
                continue
            if overlaps:
                # Zu lang zum Zusammenlegen: Überlappung abschneiden
                w.start = max(w.start, last.end)
                if w.end - w.start < 3.0:
                    w.start = max(last.end - 1.0, w.end - 3.0)
        merged.append(w)
    return merged


def _clip(w: _Window, duration: float, max_len: float) -> _Window:
    w.start = max(0.0, w.start)
    w.end = min(duration, w.end)
    if w.end - w.start > max_len:
        half = max_len / 2
        center = min(max(w.peak, w.start + half), w.end - half)
        w.start, w.end = center - half, center + half
    w.peak = min(max(w.peak, w.start), w.end)
    return w


def build_moments(
    duration: float,
    audio_clusters: list[AudioCluster],
    kf_events: list[KillfeedEvent],
    max_moments: int = 24,
    min_moments: int = 4,
    max_len: float = 14.0,
) -> list[Moment]:
    wins = [_clip(w, duration, max_len) for w in _merge(_candidates(audio_clusters, kf_events), max_len)]
    wins = [w for w in wins if w.end - w.start >= 1.0]

    def score(w: _Window) -> float:
        return w.audio + 2.0 * w.kills

    selected = sorted(wins, key=score, reverse=True)[:max_moments]

    # Zu wenig Signal (z.B. ohne Ton oder sehr kurzer Clip) → gleichmäßig auffüllen
    if len(selected) < min_moments and duration > 0:
        missing = min(min_moments - len(selected), max(1, int(duration // 10)))
        length = min(8.0, max_len, duration)
        slots = np.linspace(0, max(0.0, duration - length), missing + 2)[1:-1] if missing > 1 else [max(0.0, (duration - length) / 2)]
        for s in slots:
            s = float(s)
            if any(not (s + length <= w.start or s >= w.end) for w in selected):
                continue
            selected.append(_Window(s, s + length, s + length / 2, 0.0, sources={"uniform"}))

    selected.sort(key=lambda w: w.start)
    return [
        Moment(
            index=i,
            start=round(w.start, 2),
            end=round(w.end, 2),
            peak=round(w.peak, 2),
            score=round(score(w), 3),
            sources=sorted(w.sources),
            killfeed_events=w.kills,
            audio_onsets=w.onsets,
        )
        for i, w in enumerate(selected)
    ]
