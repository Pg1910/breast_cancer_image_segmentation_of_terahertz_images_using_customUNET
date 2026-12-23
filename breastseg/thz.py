"""Terahertz scans: values, reference outlines and training pictures.

Each scan in data/terahertz is an 8-bit map of signal strength, 0 to 255 on that
scan's own colour bar. They were read back from the pictures saved in the project
notebook, because the original scan files are not in this repository.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "terahertz"
SIZE = 256
STRONG = 0.70  # The reference outline: signal above 70% of the scan's own scale.


def load_index() -> list[dict]:
    return json.loads((DATA / "index.json").read_text(encoding="utf-8"))


def load_values(name: str) -> np.ndarray:
    return cv2.imread(str(DATA / "values" / f"{name}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255


def load_picture(name: str) -> tuple[np.ndarray, np.ndarray]:
    """The original notebook picture (RGB, 256 x 256) and its reference mask."""
    im = cv2.imread(str(DATA / "pictures" / f"{name}.png"))
    ref = cv2.imread(str(DATA / "reference" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB), ref > 127


def reference(values: np.ndarray) -> np.ndarray:
    """Where the signal is strong. Single stray pixels are dropped."""
    m = (cv2.GaussianBlur(values, (3, 3), 0) >= STRONG).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def colour_rule(rgb: np.ndarray) -> np.ndarray:
    """The rule the notebook used to make its masks: mark red pixels near the centre."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    red = cv2.inRange(hsv, (0, 40, 40), (15, 255, 255)) | cv2.inRange(hsv, (165, 40, 40), (180, 255, 255))
    red = cv2.dilate(cv2.GaussianBlur(red, (5, 5), 0), np.ones((3, 3), np.uint8), iterations=2)
    h, w = red.shape
    centre = np.zeros((h, w), np.float32)
    cv2.circle(centre, (w // 2, h // 2), min(h, w) // 4, 1, -1)
    centre = cv2.GaussianBlur(centre, (31, 31), 0)
    return (0.7 * centre * red).astype(np.uint8) > 50


def simulated_values(rng: np.random.Generator) -> np.ndarray:
    """A made-up signal map: a few smooth blobs or bands plus scan-line texture.

    With nine tissue samples to learn from, these stop the network from memorising
    shapes. They are used for training only and never for scoring.
    """
    w = int(rng.integers(90, 190))
    h = int(np.clip(w * rng.uniform(0.45, 1.6), 60, 220))
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    v = np.zeros((h, w), np.float32)
    for _ in range(rng.integers(1, 6)):
        cx, cy = rng.uniform(-0.05, 1.05) * w, rng.uniform(-0.05, 1.05) * h
        sx, sy, t = rng.uniform(0.05, 0.45) * w, rng.uniform(0.04, 0.45) * h, rng.uniform(0, np.pi)
        a, b = (x - cx) * np.cos(t) + (y - cy) * np.sin(t), -(x - cx) * np.sin(t) + (y - cy) * np.cos(t)
        v += rng.uniform(0.3, 1) * np.exp(-((np.abs(a) / sx) ** rng.uniform(1.6, 5) + (np.abs(b) / sy) ** rng.uniform(1.6, 5)))
    noise = cv2.resize(rng.normal(0, 1, (max(3, h // int(rng.integers(3, 30))), max(3, w // int(rng.integers(3, 30))))).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    v += rng.uniform(0, 0.16) * noise
    if rng.random() < 0.5:  # raster lines from the stage moving back and forth
        v *= 1 + rng.uniform(0, 0.18) * np.repeat(rng.normal(0, 1, (h, 1)), w, 1).astype(np.float32)
    lo, hi = np.percentile(v, 0.5), v.max()
    v = np.clip((v - lo) / (hi - lo + 1e-6), 0, 1)
    return (v ** rng.uniform(0.7, 1.8) * rng.uniform(0.8, 1.0)).astype(np.float32)


def jet(values: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.applyColorMap((np.clip(values, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)


def draw_figure(values: np.ndarray, rng: np.random.Generator, bare: bool) -> tuple[np.ndarray, np.ndarray]:
    """Draw a scan the way it is exported: axes, tick labels and a colour bar."""
    side = 420
    canvas, mask = np.full((side, side, 3), 255, np.uint8), np.zeros((side, side), np.uint8)
    h, w = values.shape
    q = side * (rng.uniform(0.86, 1.0) if bare else rng.uniform(0.36, 0.64)) / max(h, w)
    nw, nh = max(8, int(w * q * rng.uniform(0.85, 1.15))), max(8, int(h * q))
    nw, nh = min(nw, side), min(nh, side)
    v = cv2.resize(values, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x0, y0 = (side - nw) // 2 - (0 if bare else int(rng.integers(0, 26))), (side - nh) // 2 - (0 if bare else int(rng.integers(0, 16)))
    x0, y0 = max(x0, 0), max(y0, 0)
    canvas[y0:y0 + nh, x0:x0 + nw] = jet(v)
    mask[y0:y0 + nh, x0:x0 + nw] = reference(v) * 255
    if bare:
        return canvas, mask
    font, s = cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.34, 0.55)
    bw, bx = int(rng.integers(8, 15)), x0 + nw + int(rng.integers(8, 20))
    canvas[y0:y0 + nh, bx:bx + bw] = jet(np.linspace(1, 0, nh, dtype=np.float32)[:, None].repeat(min(bw, max(side - bx, 0)), 1))
    top = rng.choice([0.2, 0.3, 0.5, 1.0, 1.4])
    for i in range(1, 5):
        cv2.putText(canvas, f"{top * i / 5:.2g}", (bx + bw + 3, y0 + nh - int(nh * i / 5) + 4), font, s, (40, 40, 40), 1, cv2.LINE_AA)
    for i in range(0, 4):
        cv2.putText(canvas, str(i * 5), (x0 + int(nw * i / 3.6) - 5, y0 + nh + 17), font, s, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.putText(canvas, str(i * 5), (max(x0 - 24, 0), y0 + nh - int(nh * i / 3.6)), font, s, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(canvas, "X(mm)", (x0 + nw // 2 - 22, y0 + nh + 36), font, s, (40, 40, 40), 1, cv2.LINE_AA)
    return canvas, mask


def training_picture(values: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """One 256 x 256 training picture and its mask.

    The picture and the mask always go through the same flip, turn and crop. The
    colours of the picture are then disturbed, but never the mask.
    """
    im, mask = draw_figure(values, rng, bare=rng.random() < 0.25)
    side = im.shape[0]
    m = cv2.getRotationMatrix2D((side / 2, side / 2), rng.uniform(-18, 18), SIZE / side * rng.uniform(1.0, 1.25))
    sx = rng.uniform(0.88, 1.12)
    m = np.diag([sx, 1.0]) @ m
    m[:, 2] += SIZE / 2 - m[:, :2] @ [side / 2, side / 2] - m[:, 2] + rng.uniform(-14, 14, 2)
    grey = int(rng.integers(110, 256))
    im = cv2.warpAffine(im, m, (SIZE, SIZE), flags=cv2.INTER_AREA, borderValue=(grey,) * 3)
    mask = cv2.warpAffine(mask, m, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderValue=0)
    for axis in (0, 1):
        if rng.random() < 0.5:
            im, mask = cv2.flip(im, axis), cv2.flip(mask, axis)

    x = im.astype(np.float32)
    if rng.random() < 0.85:
        x *= rng.uniform(0.7, 1.3)
        x = (x - x.mean()) * rng.uniform(0.7, 1.35) + x.mean()
        g = x.mean(2, keepdims=True)
        x = np.clip(g + (x - g) * rng.uniform(0.6, 1.35), 0, 255)
        hsv = cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_RGB2HSV)
        hsv[..., 0] = (hsv[..., 0].astype(int) + int(rng.integers(-18, 19))) % 180
        x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32)
    if rng.random() < 0.6:
        x = 0.8 * x + 0.2 * cv2.GaussianBlur(x, (0, 0), 10)
    if rng.random() < 0.4:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.4, 1.2))
    if rng.random() < 0.5:
        x += rng.normal(0, rng.uniform(1, 9), x.shape)
    return np.clip(x, 0, 255).astype(np.uint8), (mask > 127).astype(np.uint8)
