<div align="center">

# 🎯 Ironsight

**Camera-only pose estimation of a non-cooperative spacecraft, trained on synthetic renders and tested on real lab imagery.**

[![CI](https://github.com/ScottishTrooper/Ironsight/actions/workflows/ci.yml/badge.svg)](https://github.com/ScottishTrooper/Ironsight/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/code-MIT-green)
![Dataset](https://img.shields.io/badge/dataset-SPEED%2B-orange)

</div>

---

## Why this matters

On-orbit servicing, inspection and debris removal all depend on one capability: a chaser
spacecraft must know the **position and orientation (pose)** of a target that offers no help.
The target has no beacons, no markers and no communication. Often the only sensor is a single camera.

The catch is that **you can't collect thousands of labelled photos in orbit**. Models are trained on
computer renders and must then work on real imagery with harsh sunlight, lens glare, Earth-albedo
lighting and sensor noise. This **sim-to-real domain gap** is the central problem this project tackles.

Ironsight is built on **SPEED+** (Stanford SLAB × ESA), the standard benchmark for this problem:

| Domain | Images | Source | Used for |
|---|---|---|---|
| `synthetic` | 59,960 | OpenGL renders | Training and validation |
| `lightbox` | 6,740 | Real mock-up in Stanford's TRON robotic testbed, diffuse Earth-like light | Testing only |
| `sunlamp` | 2,791 | Same mock-up under a sun-simulating arc lamp | Testing only |

The model **never sees a real image during training**.

---

## How it works

```
                 ┌──────────────┐   rough     ┌──────────────┐  11 keypoint   ┌────────────────────┐
 camera image ──►│ Pass 1: full │──keypoints─►│ Pass 2: crop │───heatmaps────►│ confidence filter  │
                 │    frame     │   → crop    │ around target│  + confidence  │ EPnP + RANSAC + LM │──► pose (q, t)
                 └──────────────┘             └──────────────┘                └────────────────────┘
                        └──────── one shared network ───────┘
```

1. **Coarse pass:** the full frame is letterboxed into the network to roughly locate the spacecraft.
2. **Fine pass:** a square crop around the target is re-processed for precise localisation.
3. **Keypoints:** the network predicts heatmaps for 11 known 3D points (8 body corners and 3 antenna tips).
4. **Geometry:** matching 2D detections to the known 3D model with Perspective-n-Point gives the pose. Low-confidence points are dropped, RANSAC rejects outliers, Levenberg–Marquardt refines, and physically implausible solutions are rejected.

### Design choices

| Component | Choice | Rationale |
|---|---|---|
| Network | ResNet backbone + deconvolution heatmap head (stride 4) | Strong, simple, exportable baseline |
| Two passes, one model | Training mixes whole-frame and cropped views | Coarse-to-fine without a separate detector |
| Loss | Foreground-weighted heatmap MSE | Plain MSE collapsed to all-zero heatmaps in testing; up-weighting keypoint regions fixed it |
| Domain gap | Domain randomisation: glare and lens streaks, gamma/contrast, structured background, noise, motion/defocus blur, occlusion, JPEG, polarity flip | Targets the specific differences between renders and the lab |
| Pose solver | Confidence-gated EPnP + RANSAC + LM, with a range check | Rejects bad keypoints rather than averaging them in |
| Metric | Official SPEC2021 score (thresholds 0.169° and 2.173 mm/m) | Directly comparable with published results |
| Deployment | ONNX export with optional INT8 quantisation | CPU, edge and in-browser inference |

---

## Results

> 🚧 **Training in progress.** The table will be filled from Kaggle GPU runs. Lower score is better.

| Model | Domain randomisation | Synthetic val | Lightbox | Sunlamp |
|---|---|---|---|---|
| ResNet-34 | ✗ | – | – | – |
| ResNet-34 | ✓ | – | – | – |
| *SPNv2, φ=3 (reference)* | heavy + multi-task | – | *0.142* | *0.230* |

*Reference numbers are from the official [SPNv2 repository](https://github.com/tpark94/spnv2) (Park & D'Amico).*

The headline experiment is the **augmentation ablation**: identical models with and without domain
randomisation, measured on the real-lab domains.

---

## Quickstart

```bash
git clone https://github.com/ScottishTrooper/Ironsight.git
cd Ironsight
pip install -e ".[dev]"
pytest -q            # 51 tests; CPU only, no
