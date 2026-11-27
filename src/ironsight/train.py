"""Train the keypoint network on SPEED+ synthetic images.

    python -m ironsight.train --root /kaggle/input/speedplus/speedplusv2 --out runs/r34_base \
        --backbone resnet34 --epochs 30 --batch 32

Validation runs the full pipeline (coarse-to-fine + PnP) and reports the
SPEC2021 score, so "best.pt" is chosen on the metric that actually matters.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data import Camera, SpeedPlusDataset
from .evaluate import evaluate
from .infer import PoseEstimator
from .model import KeypointNet, heatmap_loss


class _TorchDS(Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, hm, vis = self.ds[i]
        return torch.from_numpy(x), torch.from_numpy(hm), torch.from_numpy(vis)


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="runs/exp")
    ap.add_argument("--backbone", default="resnet34", choices=["resnet18", "resnet34", "resnet50"])
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--input-size", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--aug-strength", type=float, default=1.0, help="0 disables domain randomization")
    ap.add_argument("--p-full", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--val-limit", type=int, default=500, help="images used for full-pipeline validation")
    ap.add_argument("--hil-limit", type=int, default=0, help=">0: also score lightbox/sunlamp each epoch (monitoring only)")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = vars(a)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    train_ds = SpeedPlusDataset(a.root, "synthetic", "train", a.input_size, train=True, p_full=a.p_full,
                                aug_strength=a.aug_strength, max_items=a.max_train, seed=a.seed)
    val_ds = SpeedPlusDataset(a.root, "synthetic", "validation", a.input_size, train=False)
    cam = Camera.load(Path(a.root) / "camera.json")
    hil = {}
    if a.hil_limit:
        for d in ("lightbox", "sunlamp"):
            if (Path(a.root) / d / "test.json").exists():
                hil[d] = SpeedPlusDataset(a.root, d, "test", a.input_size, train=False)

    model = KeypointNet(a.backbone, pretrained=not a.no_pretrained).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps = a.epochs * max(1, len(train_ds) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    log_path = out / "log.csv"
    best = float("inf")
    for ep in range(a.epochs):
        train_ds.epoch = ep
        dl = DataLoader(_TorchDS(train_ds), batch_size=a.batch, shuffle=True, num_workers=a.workers,
                        pin_memory=dev == "cuda", drop_last=True)
        model.train()
        t0, losses = time.time(), []
        for x, hm, vis in dl:
            x, hm, vis = x.to(dev, non_blocking=True), hm.to(dev), vis.to(dev)
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=dev == "cuda"):
                pred = model(x)
            loss = heatmap_loss(pred.float(), hm, vis)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if sched.last_epoch < steps - 1:
                sched.step()
            losses.append(loss.item())

        est = PoseEstimator(model, cam, a.input_size, dev)
        row = {"epoch": ep, "train_loss": float(np.mean(losses)), "sec": round(time.time() - t0, 1)}
        summ, _ = evaluate(est, val_ds, a.val_limit)
        row.update({f"val_{k}": v for k, v in summ.items()})
        for d, ds in hil.items():
            s, _ = evaluate(est, ds, a.hil_limit)
            row[f"{d}_score"] = s["score"]
        model.train()

        ck = {"model": model.state_dict(), "config": cfg, "epoch": ep, "val": summ}
        torch.save(ck, out / "last.pt")
        if summ["score"] < best:  # selection uses synthetic val ONLY (no HIL leakage)
            best = summ["score"]
            torch.save(ck, out / "best.pt")
        new = not log_path.exists()
        with open(log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new:
                w.writeheader()
            w.writerow(row)
        print(json.dumps(row))
    return best


if __name__ == "__main__":
    main()
