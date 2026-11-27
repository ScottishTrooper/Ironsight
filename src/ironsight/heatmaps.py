"""Gaussian keypoint heatmaps: encoding targets and decoding predictions."""
from __future__ import annotations

import numpy as np


def encode(kpts: np.ndarray, size: int, stride: int, sigma: float = 2.0):
    """kpts: Kx2 pixel coords in the network input (size x size).
    Returns (K x H x H float32 heatmaps, K visibility mask)."""
    h = size // stride
    ys, xs = np.mgrid[0:h, 0:h].astype(np.float32)
    K = len(kpts)
    maps = np.zeros((K, h, h), np.float32)
    vis = np.zeros(K, np.float32)
    for k, (x, y) in enumerate(kpts):
        cx, cy = x / stride, y / stride
        if -1 <= cx < h + 1 and -1 <= cy < h + 1:
            maps[k] = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))
            vis[k] = 1.0
    return maps, vis


def decode(maps: np.ndarray, stride: int):
    """maps: K x H x W. Returns (Kx2 coords in input pixels, K confidences).
    Argmax with quadratic sub-pixel refinement."""
    K, H, W = maps.shape
    coords = np.zeros((K, 2), np.float64)
    conf = np.zeros(K, np.float64)
    for k in range(K):
        m = maps[k]
        idx = int(np.argmax(m))
        y, x = divmod(idx, W)
        conf[k] = float(m[y, x])
        dx = dy = 0.0
        if 0 < x < W - 1:
            den = m[y, x - 1] - 2 * m[y, x] + m[y, x + 1]
            if den < 0:
                dx = 0.5 * (m[y, x - 1] - m[y, x + 1]) / den
        if 0 < y < H - 1:
            den = m[y - 1, x] - 2 * m[y, x] + m[y + 1, x]
            if den < 0:
                dy = 0.5 * (m[y - 1, x] - m[y + 1, x]) / den
        coords[k] = ((x + np.clip(dx, -0.5, 0.5)) * stride, (y + np.clip(dy, -0.5, 0.5)) * stride)
    return coords, conf
