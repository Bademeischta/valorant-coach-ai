"""Synthetische Ego-Perspektive für Tests der Schussanalyse.

Rendert eine einfache 3D-Szene per Raycasting (ferne Wand oben, nahe Kiste unten) mit
korrekter Perspektive: Eine Kameradrehung erzeugt echte Rotationsbewegung, seitliches
Laufen erzeugt Parallaxe. Dazu kommen Waffenmodell (Wippen, Rückstoß, Mündungsfeuer),
Munitionsanzeige, Fadenkreuz und Schussgeräusche in der Tonspur.
"""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

W, H, FPS = 640, 360, 30
HFOV = 103.0
SAMPLE_RATE = 44_100


@dataclass
class CameraState:
    yaw_deg: float = 0.0
    x: float = 0.0
    z: float = 0.0
    moving: bool = False
    y: float = 0.0  # Höhe (negativ = nach oben, wie Bildkoordinaten)


@dataclass
class Scenario:
    duration: float
    motion: Callable[[float], CameraState]
    own_shots: list[float] = field(default_factory=list)
    enemy_shots: list[float] = field(default_factory=list)
    start_ammo: int = 25
    gun_side: str = "right"                  # "left" = Linkshänder-Waffenmodell
    ammo_box: tuple[int, int] = (372, 326)   # linke obere Ecke der Munitionsanzeige


def _texture(seed: int, size: int = 2048) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, (size, size), dtype=np.uint8)
    tex = cv2.GaussianBlur(noise, (0, 0), 2.0)
    return cv2.normalize(tex, None, 20, 235, cv2.NORM_MINMAX)


_FAR = _texture(1)
_NEAR = _texture(2)
_FOCAL = (W / 2) / np.tan(np.radians(HFOV) / 2)
_U, _V = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
_DX = (_U - (W - 1) / 2) / _FOCAL
_DY = (_V - (H - 1) / 2) / _FOCAL
_UPPER = _V < H * 0.55


def _render_scene(cam: CameraState) -> np.ndarray:
    yaw = np.radians(cam.yaw_deg)
    wx = np.cos(yaw) * _DX + np.sin(yaw)
    wz = -np.sin(yaw) * _DX + np.cos(yaw)
    out = np.empty((H, W), dtype=np.uint8)
    for plane_z, tex, mask in ((20.0, _FAR, _UPPER), (3.0, _NEAR, ~_UPPER)):
        scale = _FOCAL / plane_z  # ~1 Texel pro Bildpunkt in Blickrichtung
        t = (plane_z - cam.z) / np.maximum(wz, 1e-3)
        map_x = ((cam.x + t * wx) * scale + 1024).astype(np.float32)
        map_y = ((cam.y + t * _DY) * scale + 1024).astype(np.float32)
        rendered = cv2.remap(tex, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        out[mask] = rendered[mask]
    return out


def _draw_overlay(frame: np.ndarray, t: float, cam: CameraState, scenario: Scenario, ammo: int) -> None:
    # Waffenmodell unten rechts: wippt beim Laufen, springt beim Schuss
    bob_x = 4 * np.sin(2 * np.pi * 1.6 * t) if cam.moving else 0.0
    bob_y = 7 * abs(np.sin(2 * np.pi * 1.6 * t)) if cam.moving else 0.0
    recoil = max((22 * np.exp(-(t - s) / 0.05) for s in scenario.own_shots if 0 <= t - s < 0.15), default=0.0)
    ox, oy = int(round(bob_x)), int(round(bob_y - recoil))
    mirror = scenario.gun_side == "left"

    def px(x: int) -> int:
        return W - 1 - x if mirror else x

    gun = np.array([[px(x), y] for x, y in [[430, 330], [630, 330], [625, 260], [520, 228], [470, 222], [440, 250]]],
                   dtype=np.int32)
    cv2.fillPoly(frame, [gun + ((-ox if mirror else ox), oy)], (70, 75, 80))
    for k in range(6):  # Struktur auf der Waffe
        x0, x1 = px(470 + 25 * k), px(480 + 25 * k)
        cv2.line(frame, (x0 + ox, 240 + oy), (x1 + ox, 320 + oy), (120, 125, 130), 3)
    if any(0 <= t - s < 0.04 for s in scenario.own_shots):
        cv2.circle(frame, (px(462) + ox, 220 + oy), 26, (180, 240, 255), -1)
    # Munitionsanzeige auf HUD-Hintergrund
    ax, ay = scenario.ammo_box
    cv2.rectangle(frame, (ax, ay), (ax + 114, ay + 30), (25, 25, 25), -1)
    cv2.putText(frame, f"{ammo:02d}", (ax + 18, ay + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2, cv2.LINE_AA)
    # Statisches Fadenkreuz
    cx, cy = W // 2, H // 2
    cv2.line(frame, (cx - 6, cy), (cx + 6, cy), (0, 255, 255), 1)
    cv2.line(frame, (cx, cy - 6), (cx, cy + 6), (0, 255, 255), 1)


def _audio(scenario: Scenario) -> bytes:
    n = int(scenario.duration * SAMPLE_RATE)
    rng = np.random.default_rng(3)
    audio = rng.normal(0, 0.004, n)
    for s in [*scenario.own_shots, *scenario.enemy_shots]:
        i = int(s * SAMPLE_RATE)
        length = int(0.012 * SAMPLE_RATE)
        audio[i : i + length] += rng.uniform(-0.9, 0.9, min(length, n - i))
    return (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()


def render(scenario: Scenario, path: Path) -> Path:
    frames = []
    ammo = scenario.start_ammo
    for i in range(int(scenario.duration * FPS)):
        t = i / FPS
        ammo = scenario.start_ammo - sum(1 for s in scenario.own_shots if s <= t)
        cam = scenario.motion(t)
        frame = cv2.cvtColor(_render_scene(cam), cv2.COLOR_GRAY2BGR)
        _draw_overlay(frame, t, cam, scenario, ammo)
        frames.append(frame.tobytes())
    with tempfile.TemporaryDirectory() as tmp:
        audio_path = Path(tmp) / "audio.raw"
        audio_path.write_bytes(_audio(scenario))
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y",
             "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{W}x{H}", "-framerate", str(FPS), "-i", "-",
             "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", str(audio_path),
             "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-shortest", str(path)],
            input=b"".join(frames), check=True,
        )
    return path


# ---------------------------------------------------------------------------
# Bausteine für Bewegungsabläufe
# ---------------------------------------------------------------------------
RUN_SPEED = 5.4  # m/s, Laufgeschwindigkeit in Valorant


def still(yaw: float = 0.0, x: float = 0.0) -> Callable[[float], CameraState]:
    return lambda t: CameraState(yaw, x, 0.0, False)


def strafe(speed: float = RUN_SPEED) -> Callable[[float], CameraState]:
    return lambda t: CameraState(0.0, speed * t, 0.0, True)


def flick_before(shots: list[float], degrees: float = 30.0, duration: float = 0.18) -> Callable[[float], CameraState]:
    """Steht still und reißt vor jedem Schuss die Maus um `degrees` herum (Ende kurz vor dem Schuss)."""

    def motion(t: float) -> CameraState:
        yaw = 0.0
        for k, s in enumerate(shots):
            start, end = s - 0.02 - duration, s - 0.02
            direction = 1 if k % 2 == 0 else -1
            if t >= end:
                yaw += direction * degrees
            elif t > start:
                yaw += direction * degrees * (t - start) / duration
        return CameraState(yaw, 0.0, 0.0, False)

    return motion


def counter_strafe_before(shots: list[float], stop_before: float = 0.12, run: float = 0.5) -> Callable[[float], CameraState]:
    """Läuft vor jedem Schuss seitlich und stoppt `stop_before` Sekunden vor dem Schuss."""

    def motion(t: float) -> CameraState:
        x = 0.0
        moving = False
        for k, s in enumerate(shots):
            start, stop = s - stop_before - run, s - stop_before
            direction = 1 if k % 2 == 0 else -1
            if t >= stop:
                x += direction * RUN_SPEED * run
            elif t > start:
                x += direction * RUN_SPEED * (t - start)
                moving = True
        return CameraState(0.0, x, 0.0, moving)

    return motion


def sequence(*parts: tuple[float, Callable[[float], CameraState]]) -> Callable[[float], CameraState]:
    """Verkettet Abschnitte [(Startzeit, Bewegung), ...]; jede Bewegung bekommt globale Zeit."""

    def motion(t: float) -> CameraState:
        current = parts[0][1]
        for start, fn in parts:
            if t >= start:
                current = fn
        return current(t)

    return motion


def jump(at: float, height: float = 0.6, duration: float = 0.6) -> Callable[[float], CameraState]:
    """Steht und springt bei `at` (Parabel), ohne Kameradrehung."""

    def motion(t: float) -> CameraState:
        u = (t - at) / duration
        y = -4 * height * u * (1 - u) if 0 <= u <= 1 else 0.0
        return CameraState(0.0, 0.0, 0.0, 0 <= u <= 1, y)

    return motion
