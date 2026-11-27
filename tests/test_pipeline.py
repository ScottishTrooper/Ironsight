import numpy as np
import torch

from ironsight import augment, heatmaps
from ironsight.data import (Camera, SpeedPlusDataset, apply_affine, crop_matrix, invert_affine)
from ironsight.infer import PoseEstimator
from ironsight.keypoints import NUM_KEYPOINTS
from ironsight.model import KeypointNet, heatmap_loss


def test_heatmap_encode_decode_subpixel():
    pts = np.array([[37.3, 101.8], [200.6, 12.2], [371.0, 366.4]])
    maps, vis = heatmaps.encode(pts, 384, 4, 2.0)
    dec, conf = heatmaps.decode(maps, 4)
    assert vis.tolist() == [1, 1, 1]
    assert np.abs(dec - pts).max() < 1.0 and conf.min() > 0.5


def test_heatmap_out_of_crop_invisible():
    maps, vis = heatmaps.encode(np.array([[-50.0, 10.0]]), 384, 4)
    assert vis[0] == 0 and maps.max() == 0


def test_affine_roundtrip():
    M = crop_matrix(800, 500, 300, 384, angle_deg=17)
    p = np.random.default_rng(0).uniform(0, 1000, (11, 2))
    assert np.allclose(apply_affine(invert_affine(M), apply_affine(M, p)), p, atol=1e-6)


def test_augment_preserves_shape_and_dtype():
    rng = np.random.default_rng(0)
    img = (rng.uniform(0, 255, (384, 384))).astype(np.uint8)
    for _ in range(30):
        out = augment.randomize(img, rng, 1.0)
        assert out.shape == img.shape and out.dtype == np.uint8
    assert np.array_equal(augment.randomize(img, rng, 0.0), img)


def test_dataset_targets_match_labels(fake_root):
    ds = SpeedPlusDataset(fake_root, "synthetic", "train", input_size=256, train=False)
    x, hm, vis = ds[0]
    assert x.shape == (3, 256, 256) and hm.shape == (NUM_KEYPOINTS, 64, 64)
    assert vis.sum() == NUM_KEYPOINTS  # eval crop contains every keypoint
    dec, _ = heatmaps.decode(hm, 4)
    cx, cy, side = __import__("ironsight.data", fromlist=["bbox_view"]).bbox_view(ds.keypoints_2d(0), 1.25)
    back = apply_affine(invert_affine(crop_matrix(cx, cy, side, 256)), dec)
    assert np.abs(back - ds.keypoints_2d(0)).max() < 2.0


def test_train_mode_is_deterministic_per_epoch(fake_root):
    ds = SpeedPlusDataset(fake_root, "synthetic", "train", input_size=128, train=True, seed=3)
    a, b = ds[1][0], ds[1][0]
    ds.epoch = 1
    c = ds[1][0]
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_model_shapes_and_loss_decreases():
    torch.manual_seed(0)
    m = KeypointNet("resnet18", pretrained=False)
    x = torch.randn(2, 3, 128, 128)
    tgt = torch.zeros(2, NUM_KEYPOINTS, 32, 32)
    tgt[:, :, 10, 12] = 1.0
    vis = torch.ones(2, NUM_KEYPOINTS)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    first = None
    for _ in range(15):
        loss = heatmap_loss(m(x), tgt, vis)
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert m(x).shape == (2, NUM_KEYPOINTS, 32, 32)
    assert loss.item() < first


class _OracleNet(torch.nn.Module):
    """Returns perfect heatmaps for one known image: isolates the inference glue."""
    stride = 4

    def __init__(self, k2d_original, size):
        super().__init__()
        self.k, self.size, self.calls = k2d_original, size, []
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        M = self.calls.pop(0)
        hm, _ = heatmaps.encode(apply_affine(M, self.k), self.size, 4, 2.0)
        return torch.from_numpy(hm)[None]


def test_estimator_with_oracle_recovers_pose(fake_root, monkeypatch):
    from ironsight import infer
    from ironsight.metrics import pose_score
    ds = SpeedPlusDataset(fake_root, "synthetic", "validation", input_size=256, train=False)
    cam = Camera.load(fake_root / "camera.json")
    net = _OracleNet(ds.keypoints_2d(0), 256)
    real = infer.crop_matrix

    def spy(*a, **k):
        M = real(*a, **k)
        net.calls.append(M)
        return M
    monkeypatch.setattr(infer, "crop_matrix", spy)
    res = PoseEstimator(net, cam, 256, "cpu")(ds.image(0))
    q, t = ds.pose(0)
    et, eq, *_ = pose_score(res.q, res.t, q, t)
    assert res.ok and eq < 1.0 and et / np.linalg.norm(t) < 0.01


def test_evaluate_runs_end_to_end(fake_root):
    from ironsight.evaluate import evaluate
    ds = SpeedPlusDataset(fake_root, "lightbox", "test", input_size=128, train=False)
    est = PoseEstimator(KeypointNet("resnet18", pretrained=False), Camera.load(fake_root / "camera.json"), 128, "cpu")
    summ, rows = evaluate(est, ds, limit=3)
    assert summ["n"] == 3 and len(rows) == 3 and np.isfinite(summ["score"])


def test_train_cli_smoke(fake_root, tmp_path):
    from ironsight.train import main
    best = main(["--root", str(fake_root), "--out", str(tmp_path / "run"), "--backbone", "resnet18",
                 "--no-pretrained", "--input-size", "128", "--epochs", "1", "--batch", "4",
                 "--workers", "0", "--val-limit", "2", "--hil-limit", "2"])
    assert (tmp_path / "run" / "best.pt").exists() and (tmp_path / "run" / "log.csv").exists()
    assert np.isfinite(best)


def test_onnx_export_matches_torch(tmp_path):
    import onnxruntime as ort
    from ironsight.export import export
    m = KeypointNet("resnet18", pretrained=False).eval()
    p = export(m, tmp_path / "m.onnx", input_size=128)
    x = torch.randn(1, 3, 128, 128)
    ref = m(x).detach().numpy()
    out = ort.InferenceSession(str(p)).run(None, {"image": x.numpy()})[0]
    assert np.abs(out - ref).max() < 1e-3
