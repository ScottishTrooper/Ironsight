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
pytest -q            # 51 tests; CPU only, no dataset required
```

### Train and evaluate

```bash
# 1. Download SPEED+ (2023 version with lab labels; resumable, ~17 GB)
python scripts/fetch_speedplus.py --dest /data/speedplusv2.zip
# 2. Halve resolution straight from the zip (labels stay valid; the camera matrix is rescaled)
python scripts/downscale_speedplus.py --src /data/speedplusv2.zip --dst /data/sp_half --factor 0.5

# 3. Train on synthetic only
python -m ironsight.train --root /data/sp_half --out runs/r34 --backbone resnet34 --epochs 20 --batch 32

# 4. Evaluate on real lab images
python -m ironsight.evaluate --root /data/sp_half --ckpt runs/r34/best.pt --domain lightbox --split test
python -m ironsight.evaluate --root /data/sp_half --ckpt runs/r34/best.pt --domain sunlamp  --split test

# 5. Export for CPU or browser
python -m ironsight.export --ckpt runs/r34/best.pt --out runs/r34/ironsight.onnx --int8
```

**On Kaggle:** open [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb). It downloads the dataset itself, then runs setup, a
keypoint-overlay sanity check on all three domains, the baseline, the ablation, the evaluation and the export.

---

## Validation discipline

- **No test leakage:** checkpoints are selected on **synthetic validation only**. Lab-domain scores are logged for monitoring and never used for model selection.
- **Failures count:** a failed pose solve scores a π penalty, so a model can't look good by quietly skipping hard images.
- **Tested maths, not just tested code:**
  - quaternion/DCM round-trips and sign ambiguity
  - exact PnP recovery, including with lens distortion and gross outliers
  - metric values on hand-computed cases
  - sub-pixel heatmap decoding and crop-affine round-trips
  - dataset target correctness and downscaling consistency
  - an **oracle-network test** that isolates the inference glue from model quality
  - a training smoke run and ONNX/PyTorch numerical parity
- **CI** runs the full suite on every push.

---

## Repository layout

```
ironsight/
├── src/ironsight/
│   ├── geometry.py     # quaternions, projection, robust PnP
│   ├── metrics.py      # SPEC2021 score
│   ├── keypoints.py    # Tango 3D keypoint model
│   ├── data.py         # SPEED+ loader, crops, targets
│   ├── augment.py      # domain randomisation
│   ├── heatmaps.py     # Gaussian encode / sub-pixel decode
│   ├── model.py        # ResNet + deconv heatmap network, loss
│   ├── infer.py        # coarse-to-fine pose estimator
│   ├── train.py        # training CLI
│   ├── evaluate.py     # evaluation CLI
│   └── export.py       # ONNX / INT8 export
├── scripts/            # dataset download, downscaling, synthetic test-data generator
├── notebooks/          # Kaggle training notebook
├── tests/              # 51 unit and integration tests
└── .github/workflows/  # CI
```

---

## Roadmap

- [x] **v0.1** Keypoint pipeline, domain randomisation, SPEC2021 evaluation, ONNX export, test suite, CI
- [ ] **v0.2** Augmentation ablation and backbone comparison; publish results
- [ ] **v0.3** Online domain refinement: test-time adaptation of normalisation layers on unlabelled lab images
- [ ] **v0.4** Pose *tracking* on SHIRT rendezvous trajectories, with an unscented Kalman filter and relative-orbit dynamics, using heatmap confidence as measurement noise
- [ ] **v0.5** Mission-supervisor agent: tool-using go/hold/abort decisions with an evaluation set
- [ ] **v0.6** In-browser demo: INT8 ONNX with ONNX Runtime Web, image upload with a 3D wireframe overlay, and an approach replay

---

## Data, licences and credits

- **Code:** MIT (see [`LICENSE`](LICENSE)).
- **SPEED+:** Park, Märtens, Lecuyer, Izzo & D'Amico, *SPEED+: Next-Generation Dataset for Spacecraft Pose Estimation across Domain Gap* (2022). Licensed **CC BY-NC-SA 4.0** and **not redistributed here**.
- **Tango keypoints:** from SLAB's [SPNv2](https://github.com/tpark94/spnv2) repository (MIT).
- **Heatmap baseline:** Xiao, Wu & Wei, *Simple Baselines for Human Pose Estimation and Tracking* (ECCV 2018).

<div align="center">

Built by **Petrichor Greengrass**

</div>
