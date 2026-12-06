"""Kampferkennung über die Tonspur.

Schüsse sind kurze, breitbandige Transienten. Wir filtern tiefe Frequenzen weg
(Musik/Stimmen), berechnen die Kurzzeit-Energie und suchen scharfe Anstiege.
Dicht beieinanderliegende Onsets werden zu "Gefechtsfenstern" gruppiert.
Das ist eine Heuristik – sie muss nicht perfekt sein, sie wählt nur aus, welche
Stellen sich die KI genauer ansieht.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
WIN = 320  # 20 ms
HOP = 160  # 10 ms


@dataclass
class AudioCluster:
    start: float
    end: float
    peak: float
    onsets: int
    strength: float

    @property
    def score(self) -> float:
        return self.onsets * self.strength


def load_audio(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Dekodiert die Tonspur als Mono-float32 (−1..1). Leeres Array, falls kein Audio."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
        "-ar", str(sample_rate), "-f", "s16le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def _frame_energy_db(x: np.ndarray) -> np.ndarray:
    if len(x) < WIN:
        return np.zeros(0, dtype=np.float32)
    n = 1 + (len(x) - WIN) // HOP
    # Fenster-Energie über kumulative Summe: speichersparend auch bei langen Matches
    cs = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    starts = HOP * np.arange(n)
    mean_sq = (cs[starts + WIN] - cs[starts]) / WIN
    rms = np.sqrt(np.maximum(mean_sq, 0.0) + 1e-12)
    return (20.0 * np.log10(rms + 1e-9)).astype(np.float32)


def detect_onsets(x: np.ndarray, sample_rate: int = SAMPLE_RATE) -> tuple[np.ndarray, np.ndarray]:
    """Liefert (Zeitpunkte in s, Stärken) scharfer Energie-Anstiege."""
    if x.size < WIN * 4:
        return np.zeros(0), np.zeros(0)
    # Hochpass erster Ordnung: betont Knall-Transienten, dämpft Musik/Bass
    hp = np.empty_like(x)
    hp[0] = x[0]
    hp[1:] = x[1:] - 0.97 * x[:-1]
    energy = _frame_energy_db(hp)
    if energy.size < 5:
        return np.zeros(0), np.zeros(0)

    # Onset-Stärke: Anstieg gegenüber dem Mittel der letzten ~50 ms
    k = 5
    padded = np.concatenate([np.full(k, energy[0]), energy])
    kernel = np.ones(k) / k
    past = np.convolve(padded, kernel, mode="valid")[: energy.size]
    flux = np.maximum(energy - past, 0.0)

    med = float(np.median(flux))
    mad = float(np.median(np.abs(flux - med))) + 1e-6
    loud_floor = float(np.percentile(energy, 60))
    threshold = max(med + 6.0 * mad, 6.0)

    candidates = np.where((flux > threshold) & (energy > loud_floor))[0]
    if candidates.size == 0:
        return np.zeros(0), np.zeros(0)

    # Peak-Picking mit Mindestabstand 80 ms
    min_gap = 8
    picked: list[int] = []
    for i in candidates:
        if picked and i - picked[-1] < min_gap:
            if flux[i] > flux[picked[-1]]:
                picked[-1] = i
            continue
        picked.append(int(i))
    idx = np.array(picked)
    times = (idx * HOP + WIN / 2) / sample_rate
    strengths = flux[idx] / threshold
    return times, strengths


def cluster_onsets(
    times: np.ndarray,
    strengths: np.ndarray,
    gap: float = 2.5,
    min_onsets: int = 2,
) -> list[AudioCluster]:
    clusters: list[AudioCluster] = []
    if times.size == 0:
        return clusters
    start = 0
    for i in range(1, times.size + 1):
        if i == times.size or times[i] - times[i - 1] > gap:
            seg_t = times[start:i]
            seg_s = strengths[start:i]
            if seg_t.size >= min_onsets:
                clusters.append(
                    AudioCluster(
                        start=float(seg_t[0]),
                        end=float(seg_t[-1]),
                        peak=float(seg_t[int(np.argmax(seg_s))]),
                        onsets=int(seg_t.size),
                        strength=float(np.mean(seg_s)),
                    )
                )
            start = i
    return clusters


@dataclass
class AudioAnalysis:
    clusters: list[AudioCluster]
    cluster_onsets: list[float]   # Transienten innerhalb von Gefechtsfenstern
    onsets: list[float]           # alle Transienten, auch einzelne Schüsse (Taps)
    strengths: list[float]

    def shot_candidates(self, limit: int) -> list[float]:
        """Alle Transienten als Schusskandidaten; bei sehr vielen nur die stärksten."""
        if len(self.onsets) <= limit:
            return list(self.onsets)
        keep = np.argsort(self.strengths)[-limit:]
        return sorted(self.onsets[i] for i in keep)


def analyze_audio(path: str | Path) -> AudioAnalysis:
    audio = load_audio(path)
    times, strengths = detect_onsets(audio)
    clusters = cluster_onsets(times, strengths)
    in_clusters: list[float] = []
    for cluster in clusters:
        start = times.searchsorted(cluster.start)
        end = times.searchsorted(cluster.end, side="right")
        in_clusters.extend(times[start:end].tolist())
    return AudioAnalysis(clusters, in_clusters, times.tolist(), strengths.tolist())


def analyze_audio_engagements(path: str | Path) -> tuple[list[AudioCluster], list[float]]:
    """Liefert Gefechtsfenster und die erkannten Transienten innerhalb dieser Fenster."""
    analysis = analyze_audio(path)
    return analysis.clusters, analysis.cluster_onsets


def find_audio_engagements(path: str | Path) -> list[AudioCluster]:
    clusters, _ = analyze_audio_engagements(path)
    return clusters
