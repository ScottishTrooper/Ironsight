"""Domain-randomization augmentations aimed at the synthetic -> lab gap.

Lab images differ from synthetic ones mainly in illumination (diffuse Earth
albedo in `lightbox`, harsh sun with glare in `sunlamp`), sensor noise and
reflections. Every op works on a uint8 grayscale crop and leaves geometry
unchanged, so keypoint labels stay valid.
"""
from __future__ import annotations

import cv2
import numpy as np


def _brightness_contrast(img, rng):
    a = rng.uniform(0.5, 1.6)
    b = rng.uniform(-40, 40)
    return np.clip(img.astype(np.float32) * a + b, 0, 255)


def _gamma(img, rng):
    g = rng.uniform(0.5, 2.0)
    return 255.0 * (np.clip(img, 0, 255) / 255.0) ** g


def _noise(img, rng):
    sigma = rng.uniform(2, 20)
    return img + rng.normal(0, sigma, img.shape)


def _blur(img, rng):
    k = int(rng.choice([3, 5, 7]))
    if rng.random() < 0.5:
        return cv2.GaussianBlur(img, (k, k), 0)
    kern = np.zeros((k, k), np.float32)
    kern[k // 2, :] = 1.0 / k
    M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1.0)
    kern = cv2.warpAffine(kern, M, (k, k))
    return cv2.filter2D(img, -1, kern / max(kern.sum(), 1e-6))


def _glare(img, rng):
    """Bright radial bloom plus a lens streak, mimicking the sunlamp domain."""
    h, w = img.shape
    cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    r = rng.uniform(0.1, 0.6) * max(h, w)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    bloom = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * r ** 2)) * rng.uniform(60, 220)
    streak = np.zeros_like(img, dtype=np.float32)
    ang = rng.uniform(0, np.pi)
    p1 = (int(cx - 2 * w * np.cos(ang)), int(cy - 2 * w * np.sin(ang)))
    p2 = (int(cx + 2 * w * np.cos(ang)), int(cy + 2 * w * np.sin(ang)))
    cv2.line(streak, p1, p2, float(rng.uniform(40, 150)), int(rng.integers(1, 6)))
    streak = cv2.GaussianBlur(streak, (0, 0), 3)
    return img + bloom + streak


def _occlude(img, rng):
    h, w = img.shape
    out = img.copy()
    for _ in range(int(rng.integers(1, 4))):
        bw, bh = int(rng.uniform(0.05, 0.25) * w), int(rng.uniform(0.05, 0.25) * h)
        x, y = int(rng.uniform(0, w - bw)), int(rng.uniform(0, h - bh))
        out[y:y + bh, x:x + bw] = rng.uniform(0, 255)
    return out


def _background(img, rng):
    """Add low-frequency structured background (Earth limb / clouds proxy)."""
    h, w = img.shape
    small = rng.uniform(0, 1, (max(2, h // 32), max(2, w // 32))).astype(np.float32)
    bg = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC) * rng.uniform(20, 90)
    mask = (img < 20).astype(np.float32)  # only where the scene is dark space
    return img + bg * mask


def _jpeg(img, rng):
    q = int(rng.integers(30, 90))
    ok, enc = cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE).astype(np.float32) if ok else img


OPS = [(_brightness_contrast, 0.8), (_gamma, 0.5), (_background, 0.3), (_glare, 0.35),
       (_blur, 0.35), (_noise, 0.6), (_occlude, 0.25), (_jpeg, 0.3)]


def randomize(img: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Apply a random subset of ops. strength scales each op's probability."""
    out = img.astype(np.float32)
    for op, p in OPS:
        if rng.random() < p * strength:
            out = op(out, rng)
    if rng.random() < 0.1 * strength:
        out = 255.0 - out  # polarity flip: forces shape-based, not texture-based, features
    return np.clip(out, 0, 255).astype(np.uint8)
