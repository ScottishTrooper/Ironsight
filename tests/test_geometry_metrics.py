import numpy as np
import pytest

from ironsight.geometry import dcm2quat, project, quat2dcm, quat_normalize, solve_pnp
from ironsight.keypoints import TANGO_KEYPOINTS
from ironsight.metrics import THETA_Q_DEG, pose_score, rotation_error_deg, summarize

K = np.array([[2988.6, 0, 960.0], [0, 2988.3, 600.0], [0, 0, 1]])  # SPEED+-like camera


def rand_pose(rng):
    return quat_normalize(rng.normal(size=4)), np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(4, 10)])


@pytest.mark.parametrize("seed", range(20))
def test_quat_dcm_roundtrip(seed):
    q = quat_normalize(np.random.default_rng(seed).normal(size=4))
    R = quat2dcm(q)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(R), 1.0)
    assert rotation_error_deg(dcm2quat(R), q) < 1e-6


def test_quaternion_sign_ambiguity():
    q = quat_normalize([0.3, -0.5, 0.1, 0.8])
    assert rotation_error_deg(q, -q) < 1e-6


@pytest.mark.parametrize("seed", range(10))
def test_pnp_recovers_exact_pose(seed):
    q, t = rand_pose(np.random.default_rng(seed))
    p2 = project(q, t, K, None, TANGO_KEYPOINTS)
    qp, tp, n = solve_pnp(TANGO_KEYPOINTS, p2, K)
    et, eq, *_ = pose_score(qp, tp, q, t)
    assert n == len(TANGO_KEYPOINTS) and et < 1e-4 and eq < 1e-3


def test_pnp_with_distortion():
    rng = np.random.default_rng(3)
    q, t = rand_pose(rng)
    dist = np.array([-0.22, 0.17, 0.0, 0.0, 0.0])
    p2 = project(q, t, K, dist, TANGO_KEYPOINTS)
    qp, tp, _ = solve_pnp(TANGO_KEYPOINTS, p2, K, dist)
    et, eq, *_ = pose_score(qp, tp, q, t)
    assert et < 1e-3 and eq < 1e-2


def test_pnp_rejects_outliers():
    rng = np.random.default_rng(7)
    q, t = rand_pose(rng)
    p2 = project(q, t, K, None, TANGO_KEYPOINTS) + rng.normal(0, 0.5, (11, 2))
    p2[[2, 9]] += 150.0  # two grossly wrong keypoints
    qp, tp, n = solve_pnp(TANGO_KEYPOINTS, p2, K)
    et, eq, *_ = pose_score(qp, tp, q, t)
    assert n <= 9 and eq < 1.0 and et / np.linalg.norm(t) < 0.01


def test_pnp_too_few_confident_points():
    q, t = rand_pose(np.random.default_rng(0))
    p2 = project(q, t, K, None, TANGO_KEYPOINTS)
    conf = np.zeros(11)
    conf[:3] = 1.0
    assert solve_pnp(TANGO_KEYPOINTS, p2, K, weights=conf, min_conf=0.5) is None


def test_score_known_values():
    q = quat_normalize([1, 0, 0, 0])
    q90 = quat_normalize([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    t = np.array([0, 0, 10.0])
    et, eq, st, sq, s = pose_score(q90, t + [0, 0, 1.0], q, t)
    assert np.isclose(et, 1.0) and np.isclose(eq, 90.0)
    assert np.isclose(st, 0.1) and np.isclose(sq, np.pi / 2) and np.isclose(s, 0.1 + np.pi / 2)


def test_score_thresholds_zero_tiny_errors():
    q = quat_normalize([1, 0, 0, 0])
    tiny = quat_normalize([1, 0, 0, np.radians(THETA_Q_DEG) / 4])
    *_, s = pose_score(tiny, [0, 0, 10.0005], q, [0, 0, 10.0])
    assert s == 0.0


def test_summary_penalizes_failures():
    rows = [{"e_t": 0.1, "e_q": 1.0, "s_t": 0.01, "s_q": 0.02, "score": 0.03},
            {"e_t": None, "e_q": None, "s_t": None, "s_q": None, "score": None}]
    s = summarize(rows)
    assert s.n_failed == 1 and np.isclose(s.score, (0.03 + np.pi) / 2)
