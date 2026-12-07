"""Erzeugt coach/video/digit_model.npz – Prototypen für den Ziffernleser der Munitionsanzeige.

Rendert die Ziffern 0–9 in vielen serifenlosen Schriften, verzerrt sie (schmal/breit,
dick/dünn, unscharf, niedrige Auflösung, leicht gedreht) und reduziert die Beispiele pro
Ziffer per k-Means auf Prototypen. Braucht Pillow und Systemschriften (nur zum Erzeugen,
nicht zur Laufzeit).

    python scripts/build_digit_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coach.video.ammo import MODEL_PATH, glyph_features  # noqa: E402

FONT_PATTERNS = [
    "Inter-Regular", "Inter-Medium", "Inter-SemiBold", "Inter-Bold", "Inter-ExtraBold", "Inter-Black",
    "InterDisplay-Medium", "InterDisplay-SemiBold", "InterDisplay-Bold", "InterDisplay-ExtraBold",
    "Carlito-Regular", "Carlito-Bold", "DejaVuSans.ttf", "DejaVuSans-Bold", "FreeSans.ttf", "FreeSansBold",
    "LiberationSans-Regular", "LiberationSans-Bold", "Loma.otf", "Loma-Bold", "ipagp",
]
AUGMENTATIONS = 70
PROTOTYPES_PER_DIGIT = 90


def find_fonts() -> list[Path]:
    files = [p for d in ("/usr/share/fonts", "/usr/local/share/fonts") for p in Path(d).rglob("*") if p.suffix in (".ttf", ".otf")]
    picked = []
    for pattern in FONT_PATTERNS:
        stem = pattern.split(".")[0]
        match = next((f for f in files if f.stem == stem), None)
        if match:
            picked.append(match)
    return picked


def render_digit(font_path: Path, digit: int) -> np.ndarray:
    font = ImageFont.truetype(str(font_path), 96)
    img = Image.new("L", (160, 160), 0)
    ImageDraw.Draw(img).text((30, 10), str(digit), fill=255, font=font)
    arr = np.array(img)
    ys, xs = np.nonzero(arr > 128)
    return arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def augment(glyph: np.ndarray, rng: np.random.Generator) -> np.ndarray | None:
    g = glyph.copy()
    # Strichstärke
    k = int(rng.integers(-2, 3))
    if k:
        kernel = np.ones((abs(k) * 2 + 1, abs(k) * 2 + 1), np.uint8)
        g = cv2.dilate(g, kernel) if k > 0 else cv2.erode(g, kernel)
    # Schmal/breit, leichte Scherung und Drehung
    h, w = g.shape
    sx = rng.uniform(0.55, 1.15)
    shear = rng.uniform(-0.12, 0.12)
    angle = np.radians(rng.uniform(-3, 3))
    pad = 30
    canvas = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    cx, cy = canvas.shape[1] / 2, canvas.shape[0] / 2
    m = np.array([[sx * np.cos(angle), -np.sin(angle) + shear, 0], [np.sin(angle), np.cos(angle), 0]], np.float32)
    m[:, 2] = [cx - m[0, 0] * cx - m[0, 1] * cy, cy - m[1, 0] * cx - m[1, 1] * cy]
    canvas = cv2.warpAffine(canvas, m, (canvas.shape[1], canvas.shape[0]))
    # Niedrige Auflösung: auf 9–44 px Höhe verkleinern, dann wieder hoch
    target_h = int(rng.integers(9, 45))
    scale = target_h / max(h, 1)
    small = cv2.resize(canvas, (max(2, int(canvas.shape[1] * scale)), max(2, int(canvas.shape[0] * scale))),
                       interpolation=cv2.INTER_AREA)
    if rng.random() < 0.6:
        small = cv2.GaussianBlur(small, (0, 0), rng.uniform(0.3, 0.9))
    noisy = np.clip(small.astype(np.float32) + rng.normal(0, rng.uniform(0, 18), small.shape), 0, 255).astype(np.uint8)
    _, binary = cv2.threshold(noisy, int(rng.integers(90, 170)), 255, cv2.THRESH_BINARY)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count < 2:
        return None
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w2, h2, _ = stats[biggest]
    # Teile der Ziffer (z.B. bei dünnen Schriften) zusammenhalten: alle Komponenten im Rahmen
    ys, xs = np.nonzero(binary)
    return binary[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] if len(ys) else None


def kmeans_prototypes(features: np.ndarray, k: int) -> np.ndarray:
    if len(features) <= k:
        return features
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    _, _, centers = cv2.kmeans(features.astype(np.float32), k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    return centers / np.linalg.norm(centers, axis=1, keepdims=True)


def main() -> None:
    fonts = find_fonts()
    if len(fonts) < 5:
        raise SystemExit(f"Zu wenige Schriften gefunden ({len(fonts)}).")
    print(f"{len(fonts)} Schriften: " + ", ".join(f.stem for f in fonts))
    rng = np.random.default_rng(7)
    prototypes, labels = [], []
    for digit in range(10):
        feats = []
        for font in fonts:
            base = render_digit(font, digit)
            feats.append(glyph_features(base))
            for _ in range(AUGMENTATIONS):
                glyph = augment(base, rng)
                if glyph is not None and glyph.shape[0] >= 5:
                    feats.append(glyph_features(glyph))
        protos = kmeans_prototypes(np.array(feats), PROTOTYPES_PER_DIGIT)
        prototypes.append(protos)
        labels += [digit] * len(protos)
        print(f"Ziffer {digit}: {len(feats)} Beispiele → {len(protos)} Prototypen")
    np.savez_compressed(MODEL_PATH, prototypes=np.vstack(prototypes).astype(np.float16), labels=np.array(labels, np.uint8),
                        fonts=np.array([f.stem for f in fonts]))
    print(f"Gespeichert: {MODEL_PATH} ({MODEL_PATH.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
