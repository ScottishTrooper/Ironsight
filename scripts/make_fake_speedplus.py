"""Generate a tiny dataset in the exact SPEED+ layout, for tests and CI.

The "spacecraft" is the Tango keypoint cage rendered as filled faces plus
antenna lines, so a network can genuinely learn it. Not a substitute for
real data; it only checks that the pipeline runs end to end.

    python scripts/make_fake_speedplus.py --out /tmp/fake_speedplus --n 64
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ironsight.geometry import project, quat_normalize  # noqa: E402
from ironsight.keypoints import TANGO_KEYPOINTS  # noqa: E402

W, H = 640, 400
K = [[700.0, 0, W / 2], [0, 700.0, H / 2], [0, 0, 1]]
FACES = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
ANTENNAS = [(1, 8), (2, 9), (3, 10)]


def random_pose(rng):
    q = quat_normalize(rng.normal(size=4))
    z = rng.uniform(5.0, 9.0)
    t = np.array([rng.uniform(-0.12, 0.12) * z, rng.uniform(-0.08, 0.08) * z, z])
    return q, t


FACE_SHADES = [230, 70, 120, 160, 200, 95]  # fixed per face -> orientation is observable


def render(q, t, rng, cam_K):
    from ironsight.geometry import quat2dcm
    img = np.zeros((H, W), np.uint8)
    p = project(q, t, cam_K, None, TANGO_KEYPOINTS)
    z_cam = (TANGO_KEYPOINTS @ quat2dcm(q)) [:, 2] + t[2]  # camera-frame depth (R_b2c = dcm.T)
    order = sorted(range(len(FACES)), key=lambda i: -np.mean(z_cam[FACES[i]]))  # far faces first
    for i in order:
        shade = int(np.clip(FACE_SHADES[i] + rng.integers(-15, 16), 0, 255))
        cv2.fillConvexPoly(img, p[FACES[i]].round().astype(np.int32), shade, cv2.LINE_AA)
    for j, (a, b) in enumerate(ANTENNAS):
        cv2.line(img, tuple(p[a].round().astype(int)), tuple(p[b].round().astype(int)), 255, 2 + j, cv2.LINE_AA)
    return img


def make(out: Path, n: int = 64, seed: int = 0):
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "camera.json").write_text(json.dumps({"Nu": W, "Nv": H, "cameraMatrix": K,
                                                  "distCoeffs": [0, 0, 0, 0, 0]}))
    K_np = np.array(K)
    splits = {("synthetic", "train"): n, ("synthetic", "validation"): max(4, n // 4),
              ("lightbox", "test"): max(4, n // 8), ("sunlamp", "test"): max(4, n // 8)}
    for (dom, split), m in splits.items():
        (out / dom / "images").mkdir(parents=True, exist_ok=True)
        labels = []
        for i in range(m):
            q, t = random_pose(rng)
            fn = f"{split}_{i:05d}.jpg"
            cv2.imwrite(str(out / dom / "images" / fn), render(q, t, rng, K_np))
            labels.append({"filename": fn, "q_vbs2tango_true": q.tolist(), "r_Vo2To_vbs_true": t.tolist()})
        (out / dom / f"{split}.json").write_text(json.dumps(labels))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/fake_speedplus")
    ap.add_argument("--n", type=int, default=64)
    a = ap.parse_args()
    print(make(Path(a.out), a.n))
