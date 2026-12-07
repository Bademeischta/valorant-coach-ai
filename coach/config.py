"""Zentrale Konfiguration (über Umgebungsvariablen oder eine .env-Datei)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

ROI = tuple[float, float, float, float]  # x0, y0, x1, y1 (normalisiert 0..1)


def _parse_roi(value: object) -> ROI:
    if isinstance(value, str):
        parts = [float(p) for p in value.split(",")]
    else:
        parts = [float(p) for p in value]  # type: ignore[union-attr]
    if len(parts) != 4:
        raise ValueError("ROI braucht genau 4 Werte: x0,y0,x1,y1")
    x0, y0, x1, y1 = parts
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("ROI-Werte müssen in 0..1 liegen und x0<x1, y0<y1 erfüllen")
    return (x0, y0, x1, y1)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="COACH_", env_file=".env", extra="ignore")

    # --- Speicher -------------------------------------------------------
    data_dir: Path = Path("data")

    # --- KI-Backend -----------------------------------------------------
    llm_backend: str = "local"
    model_path: Path | None = None
    effort_overview: str = "low"
    effort_moment: str = "medium"
    effort_report: str = "high"
    llm_concurrency: int = 4

    # Grobe Preise (USD pro 1M Tokens) nur für die Kostenschätzung im Report
    price_input_per_mtok: float = 4.0
    price_output_per_mtok: float = 20.0
    price_cache_write_per_mtok: float = 5.0
    price_cache_read_per_mtok: float = 0.20

    # --- Momente / Frames ----------------------------------------------
    max_moments: int = 24
    min_moments: int = 4
    frames_per_moment: int = 6
    frame_width: int = 1280
    max_moment_seconds: float = 14.0
    overview_max_frames: int = 96
    overview_min_interval: float = 4.0
    killfeed_fps: float = 4.0

    # --- HUD-Regionen (16:9, Standard-HUD) -------------------------------
    # Format in der .env: COACH_MINIMAP_ROI=0.01,0.02,0.235,0.42
    killfeed_roi: Annotated[ROI, NoDecode] = (0.72, 0.07, 0.995, 0.32)
    killfeed_ref_roi: Annotated[ROI, NoDecode] = (0.45, 0.07, 0.70, 0.32)
    minimap_roi: Annotated[ROI, NoDecode] = (0.01, 0.02, 0.235, 0.42)
    # Waffenmodell (Rückstoß, Mündungsfeuer, Wippen beim Laufen) und Munitionsanzeige.
    # Mit `python -m coach hud-check video.mp4` lässt sich prüfen, ob die Kästen passen.
    weapon_roi: Annotated[ROI, NoDecode] = (0.58, 0.55, 0.98, 0.90)
    ammo_roi: Annotated[ROI, NoDecode] = (0.58, 0.90, 0.76, 0.99)

    # --- Schussanalyse ---------------------------------------------------
    # Horizontales Sichtfeld der Aufnahme. Valorant nutzt bei 16:9 fest 103°.
    hfov_deg: float = 103.0
    # Obergrenze für akustische Schusskandidaten pro Video (die stärksten werden behalten)
    max_shot_candidates: int = 3000
    # Waffen-/Munitionsbereich pro Video automatisch suchen (Fallback: die Kästen oben)
    auto_hud: bool = True
    # Für welches Seitenverhältnis die HUD-Kästen oben gelten. Bei anderen Formaten (z.B. 1920×1324)
    # werden sie umgerechnet. 0 = nicht umrechnen (wenn du die Kästen selbst für dein Format setzt).
    hud_reference_aspect: float = 16 / 9
    # Sichtfeld aus den Kameradrehungen im Video schätzen (sonst hfov_deg bzw. aus der Kalibrierung)
    auto_fov: bool = True
    # "ammo": eigener Schuss nur bei fallender Munition (Standard).
    # "spike": Notfall ohne lesbare Munitionsanzeige – zählt auch Nachladen, experimentell.
    own_shot_mode: str = "ammo"

    # --- Upload ---------------------------------------------------------
    max_upload_mb: int = 8192

    # --- Pro-Bibliothek -------------------------------------------------
    pro_refs_per_moment: int = 3
    pro_refs_for_report: int = 6
    include_history: bool = True

    @field_validator("killfeed_roi", "killfeed_ref_roi", "minimap_roi", "weapon_roi", "ammo_roi", mode="before")
    @classmethod
    def _roi(cls, v: object) -> ROI:
        return _parse_roi(v)

    @field_validator("frames_per_moment")
    @classmethod
    def _frames(cls, v: int) -> int:
        return max(2, min(v, 12))

    @property
    def local_model_path(self) -> Path:
        return self.model_path or self.data_dir / "valorant-model.json"

    @property
    def calibration_path(self) -> Path:
        return self.data_dir / "calibration.json"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def pro_dir(self) -> Path:
        return self.data_dir / "pro_library"


@lru_cache
def get_settings() -> Settings:
    return Settings()


ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}
