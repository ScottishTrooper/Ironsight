"""SPEED+ dataset loading.

Expected layout (as distributed on Zenodo / Stanford Digital Repository):

    speedplusv2/
      camera.json
      synthetic/{train.json, validation.json, images/}
      lightbox/{test.json, images/}
      sunlamp/{test.json, images/}

Each label: {"filename": ..., "q_vbs2tango_true": [4], "r_Vo2To_vbs_true": [3]}.

Training works on square crops around the spacecraft (the second, "fine"
stage), mixed with whole-image letterboxed views (the first, "coarse" stage),
so one network serves both stages at inference.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import augment, heatmaps
from .geometry import project
from .keypoints import TANGO_KEYPOINTS

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass
class Camera:
    K: np.ndarray
    dist: np.ndarray
    width: int
    height: int

    @classmethod
    def load(cls, path: str | Path) -> "Camera":
        c = json.loads(Path(path).read_text())
        return cls(np.array(c["cameraMatrix"], np.float64),
                   np.array(c.get("distCoeffs", [0, 0, 0, 0, 0]), np.float64).reshape(-1),
                   int(c["Nu"]), int(c["Nv"]))


def load_labels(root: str | Path, domain: str, split: str) -> list[dict]:
    return json.loads((Path(root) / domain / f"{split}.json").read_text())


def crop_matrix(cx: float, cy: float, side: float, out: int, angle_deg: float = 0.0) -> np.ndarray:
    """2x3 affine mapping original pixels -> crop pixels (square of `out`)."""
    s = out / side
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, s)
    M[:, 2] += (out / 2.0 - cx, out / 2.0 - cy)
    return M


def apply_affine(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ M[:, :2].T + M[:, 2]


def invert_affine(M: np.ndarray) -> np.ndarray:
    return cv2.invertAffineTransform(M)


def to_tensor_array(gray: np.ndarray) -> np.ndarray:
    """uint8 HxW -> float32 3xHxW normalized (grayscale replicated)."""
    x = np.repeat((gray.astype(np.float32) / 255.0)[..., None], 3, axis=2)
    return ((x - MEAN) / STD).transpose(2, 0, 1).copy()


def full_view(width: int, height: int):
    """Crop params that letterbox the full image."""
    return width / 2.0, height / 2.0, float(max(width, height))


def bbox_view(kpts: np.ndarray, expand: float = 1.25, min_side: float = 64.0):
    x0, y0 = kpts.min(0)
    x1, y1 = kpts.max(0)
    side = max(x1 - x0, y1 - y0, min_side) * expand
    return (x0 + x1) / 2.0, (y0 + y1) / 2.0, float(side)


class SpeedPlusDataset:
    """Torch-style dataset (no torch import needed here)."""

    def __init__(self, root, domain="synthetic", split="train", input_size=384, stride=4,
                 sigma=2.0, train=True, p_full=0.2, aug_strength=1.0, max_items=None, seed=0):
        self.root = Path(root)
        self.domain, self.split = domain, split
        self.labels = load_labels(root, domain, split)
        if max_items:
            self.labels = self.labels[:max_items]
        self.cam = Camera.load(self.root / "camera.json")
        self.size, self.stride, self.sigma = input_size, stride, sigma
        self.train, self.p_full, self.aug_strength = train, p_full, aug_strength
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.labels)

    def image(self, i: int) -> np.ndarray:
        p = self.root / self.domain / "images" / self.labels[i]["filename"]
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(p)
        return img

    def pose(self, i: int):
        lab = self.labels[i]
        return np.array(lab["q_vbs2tango_true"], float), np.array(lab["r_Vo2To_vbs_true"], float)

    def keypoints_2d(self, i: int) -> np.ndarray:
        q, t = self.pose(i)
        return project(q, t, self.cam.K, self.cam.dist, TANGO_KEYPOINTS)

    def __getitem__(self, i: int):
        rng = np.random.default_rng((self.seed, self.epoch, i))
        img = self.image(i)
        k2d = self.keypoints_2d(i)
        if self.train and rng.random() < self.p_full:
            cx, cy, side = full_view(self.cam.width, self.cam.height)
            angle = 0.0
        else:
            expand = rng.uniform(1.1, 1.7) if self.train else 1.25
            cx, cy, side = bbox_view(k2d, expand)
            if self.train:
                cx += rng.uniform(-0.15, 0.15) * side
                cy += rng.uniform(-0.15, 0.15) * side
            angle = rng.uniform(-30, 30) if self.train else 0.0
        M = crop_matrix(cx, cy, side, self.size, angle)
        crop = cv2.warpAffine(img, M, (self.size, self.size), flags=cv2.INTER_LINEAR, borderValue=0)
        if self.train:
            crop = augment.randomize(crop, rng, self.aug_strength)
        kc = apply_affine(M, k2d)
        hm, vis = heatmaps.encode(kc, self.size, self.stride, self.sigma)
        return to_tensor_array(crop), hm, vis
