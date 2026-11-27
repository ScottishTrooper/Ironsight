"""Evaluate a checkpoint on a SPEED+ domain.

    python -m ironsight.evaluate --root /path/speedplusv2 --ckpt runs/exp/best.pt \
        --domain lightbox --split test --out runs/exp/eval_lightbox
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from .data import Camera, SpeedPlusDataset
from .infer import PoseEstimator
from .metrics import pose_score, summarize


def evaluate(estimator: PoseEstimator, ds: SpeedPlusDataset, limit: int | None = None,
             csv_path: Path | None = None):
    rows, n = [], len(ds) if limit is None else min(limit, len(ds))
    t0 = time.time()
    for i in range(n):
        q_gt, t_gt = ds.pose(i)
        res = estimator(ds.image(i))
        row = {"filename": ds.labels[i]["filename"], "n_inliers": res.n_inliers,
               "mean_conf": float(np.mean(res.confidence))}
        if res.ok:
            et, eq, st, sq, s = pose_score(res.q, res.t, q_gt, t_gt)
            row.update(e_t=et, e_q=eq, s_t=st, s_q=sq, score=s)
        else:
            row.update(e_t=None, e_q=None, s_t=None, s_q=None, score=None)
        rows.append(row)
    summ = summarize(rows).as_dict()
    summ["sec_per_image"] = (time.time() - t0) / max(n, 1)
    if csv_path:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return summ, rows


def main(argv=None):
    import torch
    from .model import KeypointNet

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--domain", default="lightbox")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = KeypointNet(cfg["backbone"], pretrained=False)
    model.load_state_dict(ck["model"])
    ds = SpeedPlusDataset(a.root, a.domain, a.split, input_size=cfg["input_size"], train=False)
    est = PoseEstimator(model, Camera.load(Path(a.root) / "camera.json"), cfg["input_size"])
    out = Path(a.out or Path(a.ckpt).parent / f"eval_{a.domain}")
    summ, _ = evaluate(est, ds, a.limit, out / "per_image.csv")
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
