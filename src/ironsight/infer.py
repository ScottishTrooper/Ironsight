"""Two-pass (coarse-to-fine) pose inference.

Pass 1: letterboxed full image -> rough keypoints -> spacecraft box.
Pass 2: square crop around the box -> precise keypoints.
Then confidence-filtered EPnP + RANSAC + LM refinement.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from . import heatmaps
from .data import Camera, apply_affine, bbox_view, crop_matrix, full_view, invert_affine, to_tensor_array
from .geometry import solve_pnp
from .keypoints import TANGO_KEYPOINTS


@dataclass
class PoseResult:
    q: np.ndarray | None
    t: np.ndarray | None
    keypoints: np.ndarray          # Kx2 in original image pixels
    confidence: np.ndarray         # K
    n_inliers: int

    @property
    def ok(self) -> bool:
        return self.q is not None


class PoseEstimator:
    def __init__(self, model: torch.nn.Module, camera: Camera, input_size: int = 384,
                 device: str | None = None, min_conf: float = 0.15, refine: bool = True):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.cam, self.size, self.min_conf, self.refine = camera, input_size, min_conf, refine
        self.stride = getattr(model, "stride", 4)

    @torch.no_grad()
    def _keypoints(self, img: np.ndarray, cx: float, cy: float, side: float):
        M = crop_matrix(cx, cy, side, self.size)
        crop = cv2.warpAffine(img, M, (self.size, self.size), flags=cv2.INTER_LINEAR, borderValue=0)
        x = torch.from_numpy(to_tensor_array(crop))[None].to(self.device)
        hm = self.model(x)[0].float().cpu().numpy()
        kc, conf = heatmaps.decode(hm, self.stride)
        return apply_affine(invert_affine(M), kc), conf

    def __call__(self, img_gray: np.ndarray) -> PoseResult:
        h, w = img_gray.shape[:2]
        k, conf = self._keypoints(img_gray, *full_view(w, h))
        if self.refine:
            good = conf >= self.min_conf
            if good.sum() >= 3:
                k2, conf2 = self._keypoints(img_gray, *bbox_view(k[good], expand=1.4))
                if np.median(conf2) >= np.median(conf) * 0.5:
                    k, conf = k2, conf2
        sol = solve_pnp(TANGO_KEYPOINTS, k, self.cam.K, self.cam.dist, weights=conf, min_conf=self.min_conf)
        if sol is None:
            return PoseResult(None, None, k, conf, 0)
        q, t, n = sol
        return PoseResult(q, t, k, conf, n)
