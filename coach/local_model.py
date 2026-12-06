"""Lokales Nächste-Nachbarn-Modell für annotierte VOD-Ausschnitte."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field, FiniteFloat, StringConstraints, TypeAdapter, ValidationError

from coach.llm.schemas import MomentAnalysis
from coach.video.frames import extract_frames, last_sample_time
from coach.video.probe import VideoError, VideoInfo, probe_video

SAMPLE_COUNT = 8
_FRAME_SIZE = (96, 54)
_GRID_SIZE = (8, 5)
_FEATURE_COUNT = (4 * SAMPLE_COUNT - 1) * _GRID_SIZE[0] * _GRID_SIZE[1]
# Abstand in den gewichteten Bildmerkmalen, keine kalibrierte Konfidenz.
_MAX_DISTANCE = 0.16

NonemptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
FeatureValue = Annotated[FiniteFloat, Field(ge=0, le=1)]


class _AnnotatedClip(BaseModel):
    video: NonemptyText
    start: Annotated[FiniteFloat, Field(ge=0)]
    end: Annotated[FiniteFloat, Field(gt=0)]
    source: NonemptyText
    analysis: MomentAnalysis


class TrainingExample(BaseModel):
    source: NonemptyText
    analysis: MomentAnalysis
    features: Annotated[list[FeatureValue], Field(min_length=_FEATURE_COUNT, max_length=_FEATURE_COUNT)]


class _ModelArtifact(BaseModel):
    version: Literal[1]
    examples: Annotated[list[TrainingExample], Field(min_length=1)]


def sample_times(start: float, end: float) -> list[float]:
    """Ein Frame aus der Mitte jedes gleich langen Zeitabschnitts."""
    step = (end - start) / SAMPLE_COUNT
    return [start + (index + 0.5) * step for index in range(SAMPLE_COUNT)]


def _pool(img: np.ndarray) -> np.ndarray:
    return cv2.resize(img, _GRID_SIZE, interpolation=cv2.INTER_AREA).ravel()


def _features(frames: list[np.ndarray]) -> np.ndarray:
    gray = [
        cv2.cvtColor(cv2.resize(frame, _FRAME_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        .astype(np.float32) / 255.0
        for frame in frames
    ]
    luminance = np.concatenate([_pool(frame) for frame in gray])
    gradients = np.concatenate([
        _pool(np.abs(cv2.Sobel(frame, cv2.CV_32F, dx, dy, ksize=3, scale=0.25)))
        for frame in gray
        for dx, dy in ((1, 0), (0, 1))
    ])
    changes = np.concatenate([_pool(np.abs(after - before)) for before, after in zip(gray, gray[1:], strict=False)])
    # Normierung pro Merkmalsgruppe, damit die Anzahl der Werte ihr Gewicht nicht verändert.
    return np.concatenate([
        values * np.float32((weight / values.size) ** 0.5)
        for values, weight in ((luminance, 0.45), (gradients, 0.25), (changes, 0.30))
    ])


class LocalModel:
    def __init__(self, examples: list[TrainingExample]):
        self._examples = tuple(examples)
        self._features = np.asarray([example.features for example in examples], dtype=np.float32)

    @classmethod
    def load(cls, path: Path) -> LocalModel:
        try:
            artifact = _ModelArtifact.model_validate_json(path.read_bytes())
        except ValidationError as error:
            raise ValueError(f"Ungültige lokale Modelldatei: {path} ({error.error_count()} Validierungsfehler).") from error
        return cls(artifact.examples)

    def predict(self, jpegs: list[bytes]) -> tuple[TrainingExample, float] | None:
        if len(jpegs) != SAMPLE_COUNT:
            raise ValueError(f"Das lokale Modell benötigt genau {SAMPLE_COUNT} Frames.")
        frames = []
        for jpeg in jpegs:
            try:
                frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR) if jpeg else None
            except cv2.error as error:
                raise ValueError("Ein Modell-Frame konnte nicht dekodiert werden.") from error
            if frame is None:
                raise ValueError("Ein Modell-Frame konnte nicht dekodiert werden.")
            frames.append(frame)
        distances = np.linalg.norm(self._features - _features(frames), axis=1)
        nearest = int(distances.argmin())
        distance = float(distances[nearest])
        if distance > _MAX_DISTANCE:
            return None
        return self._examples[nearest], distance


_MANIFEST = TypeAdapter(Annotated[list[_AnnotatedClip], Field(min_length=1)])


def train_model(manifest: Path, output: Path) -> int:
    """Erstellt aus gelabelten Ausschnitten ein lokal abrufbares Modell."""
    resolved_output = output.resolve()
    if manifest.resolve() == resolved_output:
        raise ValueError("Trainingsmanifest und Modelldatei brauchen verschiedene Pfade.")
    try:
        clips = _MANIFEST.validate_json(manifest.read_bytes())
    except ValidationError as error:
        raise ValueError(f"Ungültiges Trainingsmanifest {manifest}: {error}") from error
    examples = []
    metadata: dict[Path, VideoInfo] = {}
    for index, clip in enumerate(clips, start=1):
        relative_video = Path(clip.video)
        video = (manifest.parent / relative_video).resolve()
        if relative_video.is_absolute() or clip.end <= clip.start:
            raise ValueError(f"Trainingsbeispiel {index}: relativen Videopfad und gültigen Zeitraum angeben.")
        if resolved_output == video:
            raise ValueError(f"Trainingsbeispiel {index}: Die Modelldatei darf das Video nicht überschreiben.")
        try:
            if video not in metadata:
                metadata[video] = probe_video(video)
            info = metadata[video]
            if clip.end > info.duration:
                raise ValueError(f"Das Ende bei {clip.end:g} s liegt hinter dem Video bei {info.duration:g} s.")
            last_time = last_sample_time(info)
            times = [min(time, last_time) for time in sample_times(clip.start, clip.end)]
            frames = extract_frames(video, times)
        except (VideoError, ValueError, OSError) as error:
            raise ValueError(f"Trainingsbeispiel {index} ({clip.video}): {error}") from error
        examples.append(TrainingExample(
            source=clip.source,
            analysis=clip.analysis,
            features=np.round(_features(frames).astype(np.float64), 7).tolist(),
        ))

    output.parent.mkdir(parents=True, exist_ok=True)
    artifact = _ModelArtifact(version=1, examples=examples)
    temporary_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as file:
            temporary_path = Path(file.name)
            file.write(artifact.model_dump_json())
            file.flush()
            os.fsync(file.fileno())
        temporary_path.replace(output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return len(examples)
