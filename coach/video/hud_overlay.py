"""Bild mit den Bereichen, die die Schussanalyse verwendet (für HUD-Check und Report)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from coach.config import ROI, Settings
from coach.video.frames import extract_frame
from coach.video.shots import BOTTOM_HUD_ROI, CROSSHAIR_ROI, scene_mask


def draw_hud_overlay(
    img: np.ndarray,
    settings: Settings,
    weapon_roi: ROI,
    ammo_roi: ROI,
    heat: np.ndarray | None = None,
) -> np.ndarray:
    h, w = img.shape[:2]
    out = img.copy()
    mask = cv2.resize(scene_mask([settings.minimap_roi, settings.killfeed_roi, weapon_roi, ammo_roi]),
                      (w, h), interpolation=cv2.INTER_NEAREST)
    out[mask > 0] = (0.65 * out[mask > 0] + 0.35 * np.array([60, 200, 60])).astype(np.uint8)
    if heat is not None:
        # Rot: Bereiche, die direkt nach Schussgeräuschen sprunghaft reagieren
        level = cv2.resize(np.clip((heat - 1.5) / 4.0, 0, 1).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        red = np.zeros_like(out)
        red[..., 2] = 255
        out = (out * (1 - 0.55 * level[..., None]) + red * (0.55 * level[..., None])).astype(np.uint8)
    scale = w / 1280
    thick = max(2, int(round(2 * scale)))
    boxes = [
        ("Minimap", settings.minimap_roi, (255, 160, 60)),
        ("Killfeed", settings.killfeed_roi, (60, 160, 255)),
        ("Waffe", weapon_roi, (60, 60, 255)),
        ("Munition", ammo_roi, (40, 220, 255)),
        ("Fadenkreuz (ignoriert)", CROSSHAIR_ROI, (200, 200, 200)),
        ("HUD unten (ignoriert)", BOTTOM_HUD_ROI, (150, 150, 150)),
    ]
    for name, (x0, y0, x1, y1), color in boxes:
        p0, p1 = (int(x0 * w), int(y0 * h)), (int(x1 * w) - 1, int(y1 * h) - 1)
        cv2.rectangle(out, p0, p1, color, thick)
        cv2.putText(out, name, (p0[0] + 6, p0[1] + int(24 * scale) + 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65 * scale, color, max(1, thick - 1), cv2.LINE_AA)
    cv2.putText(out, "Gruen = Bewegungsmessung, Rot = reagiert auf Schuesse", (12, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65 * scale, (230, 230, 230), max(1, thick - 1), cv2.LINE_AA)
    return out


def save_hud_overlay(
    video: Path,
    t: float,
    settings: Settings,
    out: Path,
    weapon_roi: ROI | None = None,
    ammo_roi: ROI | None = None,
    heat: np.ndarray | None = None,
    width: int = 1280,
) -> Path:
    img = extract_frame(video, t)
    if img.shape[1] > width:
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    drawn = draw_hud_overlay(img, settings, weapon_roi or settings.weapon_roi, ammo_roi or settings.ammo_roi, heat)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), drawn, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out
