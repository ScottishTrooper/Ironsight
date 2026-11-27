"""SPEED+ / SPEC2021 pose metrics.

score = E_t / ||t_gt|| + E_q[rad], with the SPEC2021 precision thresholds:
rotation errors < 0.169 deg and normalized translation errors < 2.173e-3
are set to zero (these reflect the calibration accuracy of the TRON lab).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import quat_normalize

THETA_Q_DEG = 0.169
THETA_T = 2.173e-3


def translation_error(t_pr, t_gt) -> float:
    return float(np.linalg.norm(np.asarray(t_pr, float) - np.asarray(t_gt, float)))


def rotation_error_deg(q_pr, q_gt) -> float:
    d = abs(float(np.dot(quat_normalize(q_pr), quat_normalize(q_gt))))
    return float(np.degrees(2 * np.arccos(min(d, 1.0))))


def pose_score(q_pr, t_pr, q_gt, t_gt, apply_threshold: bool = True):
    et = translation_error(t_pr, t_gt)
    eq = rotation_error_deg(q_pr, q_gt)
    st = et / float(np.linalg.norm(t_gt))
    sq = float(np.radians(eq))
    if apply_threshold:
        st = 0.0 if st < THETA_T else st
        sq = 0.0 if eq < THETA_Q_DEG else sq
    return et, eq, st, sq, st + sq


@dataclass
class Summary:
    n: int
    n_failed: int
    e_t_m: float
    e_q_deg: float
    score_t: float
    score_q: float
    score: float

    def as_dict(self):
        return self.__dict__.copy()


def summarize(rows: list[dict], fail_penalty: float = np.pi) -> Summary:
    """rows: dicts with keys e_t, e_q, s_t, s_q, score (None values = failed)."""
    ok = [r for r in rows if r.get("score") is not None]
    nf = len(rows) - len(ok)
    mean = lambda k: float(np.mean([r[k] for r in ok])) if ok else float("nan")
    # failures count with a max-orientation penalty so they cannot hide
    score = (sum(r["score"] for r in ok) + nf * fail_penalty) / max(len(rows), 1)
    return Summary(len(rows), nf, mean("e_t"), mean("e_q"), mean("s_t"), mean("s_q"), float(score))
