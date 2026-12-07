"""Bild mit den Bereichen, die die Schussanalyse verwendet (für HUD-Check und Report)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from coach.config import Settings
from coach.video.ammo import read_magazine
from coach.video.frames import extract_frame
from coach.video.geometry import crop_roi, roi_pixels
from coach.video.shots import BOTTOM_HUD_ROI, CROSSHAIR_ROI, ShotSetup


def read_ammo_at(img: np.ndarray, setup: ShotSetup) -> int | None:
    """Munitionsstand in einem vollen Frame (None, wenn nicht lesbar)."""
    return read_magazine(crop_roi(setup.geometry.crop(img), setup.ammo_roi))


def draw_hud_overlay(img: np.ndarray, setup: ShotSetup, heat: np.ndarray | None = None) -> np.ndarray:
    """Zeichnet auf das volle Frame: Spielbildrahmen, Messbereich (grün), Reaktion auf Schüsse (rot), Kästen."""
    out = img.copy()
    x0, y0, x1, y1 = setup.geometry.content
    content = out[y0:y1, x0:x1]
    h, w = content.shape[:2]
    mask = cv2.resize(setup.mask(), (w, h), interpolation=cv2.INTER_NEAREST)
    content[mask > 0] = (0.65 * content[mask > 0] + 0.35 * np.array([60, 200, 60])).astype(np.uint8)
    if heat is not None:
        level = cv2.resize(np.clip((heat - 1.5) / 4.0, 0, 1).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        red = np.zeros_like(content)
        red[..., 2] = 255
        content[:] = (content * (1 - 0.55 * level[..., None]) + red * (0.55 * level[..., None])).astype(np.uint8)
    scale = w / 1280
    thick = max(2, int(round(2 * scale)))
    ammo_value = read_ammo_at(img, setup)
    boxes = [
        ("Minimap", setup.minimap_roi, (255, 160, 60)),
        ("Killfeed", setup.killfeed_roi, (60, 160, 255)),
        ("Waffe", setup.weapon_roi, (60, 60, 255)),
        (f"Munition: {ammo_value if ammo_value is not None else 'nicht lesbar'}", setup.ammo_roi, (40, 220, 255)),
        ("Fadenkreuz (ignoriert)", CROSSHAIR_ROI, (200, 200, 200)),
        ("HUD unten (ignoriert)", BOTTOM_HUD_ROI, (150, 150, 150)),
    ]
    for name, roi, color in boxes:
        bx0, by0, bx1, by1 = roi_pixels(roi, (w, h))
        cv2.rectangle(content, (bx0, by0), (bx1 - 1, by1 - 1), color, thick)
        cv2.putText(content, name, (bx0 + 6, max(14, by0 - 6) if by0 > h * 0.8 else by0 + int(24 * scale) + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65 * scale, color, max(1, thick - 1), cv2.LINE_AA)
    if setup.geometry.letterboxed:
        cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), (255, 255, 255), thick)
    info = (f"Spielbild {w}x{h} ({setup.geometry.aspect:.2f}:1), Sichtfeld {setup.hfov_deg:.0f} Grad "
            f"[{setup.sources.get('hfov', 'config')}]  Gruen = Bewegungsmessung, Rot = reagiert auf Schuesse")
    cv2.putText(out, info, (x0 + 12, y1 - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (230, 230, 230),
                max(1, thick - 1), cv2.LINE_AA)
    return out


def save_hud_overlay(
    video: Path,
    t: float,
    settings: Settings,
    out: Path,
    setup: ShotSetup,
    heat: np.ndarray | None = None,
    width: int = 1280,
) -> Path:
    img = draw_hud_overlay(extract_frame(video, t), setup, heat)
    _write(img, out, width)
    return out


def _write(img: np.ndarray, out: Path, width: int) -> None:
    if img.shape[1] > width:
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
