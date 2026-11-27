"""Pose geometry for SPEED+ conventions.

Conventions (match the SPEED+ labels):
  * q = [q0, q1, q2, q3], scalar first, `q_vbs2tango_true`.
  * quat2dcm(q) is the DCM from camera (VBS) frame to Tango body frame,
    so R_body->cam = quat2dcm(q).T
  * t = `r_Vo2To_vbs_true`: target origin position in the camera frame [m].
"""
from __future__ import annotations

import cv2
import numpy as np


def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    q = q / np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def quat2dcm(q: np.ndarray) -> np.ndarray:
    q0, q1, q2, q3 = quat_normalize(q)
    return np.array([
        [2*q0**2 - 1 + 2*q1**2, 2*q1*q2 + 2*q0*q3,     2*q1*q3 - 2*q0*q2],
        [2*q1*q2 - 2*q0*q3,     2*q0**2 - 1 + 2*q2**2, 2*q2*q3 + 2*q0*q1],
        [2*q1*q3 + 2*q0*q2,     2*q2*q3 - 2*q0*q1,     2*q0**2 - 1 + 2*q3**2],
    ])


def dcm2quat(dcm: np.ndarray) -> np.ndarray:
    """Inverse of quat2dcm (Shepperd's method, numerically stable)."""
    d = np.asarray(dcm, dtype=np.float64)
    tr = np.trace(d)
    cands = np.array([tr, d[0, 0], d[1, 1], d[2, 2]])
    i = int(np.argmax(cands))
    if i == 0:
        q0 = 0.5 * np.sqrt(1 + tr)
        q = [q0, (d[1, 2] - d[2, 1]) / (4*q0), (d[2, 0] - d[0, 2]) / (4*q0), (d[0, 1] - d[1, 0]) / (4*q0)]
    elif i == 1:
        q1 = 0.5 * np.sqrt(1 + 2*d[0, 0] - tr)
        q = [(d[1, 2] - d[2, 1]) / (4*q1), q1, (d[0, 1] + d[1, 0]) / (4*q1), (d[0, 2] + d[2, 0]) / (4*q1)]
    elif i == 2:
        q2 = 0.5 * np.sqrt(1 + 2*d[1, 1] - tr)
        q = [(d[2, 0] - d[0, 2]) / (4*q2), (d[0, 1] + d[1, 0]) / (4*q2), q2, (d[1, 2] + d[2, 1]) / (4*q2)]
    else:
        q3 = 0.5 * np.sqrt(1 + 2*d[2, 2] - tr)
        q = [(d[0, 1] - d[1, 0]) / (4*q3), (d[0, 2] + d[2, 0]) / (4*q3), (d[1, 2] + d[2, 1]) / (4*q3), q3]
    return quat_normalize(np.array(q))


def project(q: np.ndarray, t: np.ndarray, K: np.ndarray, dist: np.ndarray | None,
            points_body: np.ndarray) -> np.ndarray:
    """Project Nx3 body-frame points to Nx2 pixel coordinates."""
    R = quat2dcm(q).T
    rvec, _ = cv2.Rodrigues(R)
    dist = np.zeros(5) if dist is None else np.asarray(dist, dtype=np.float64).reshape(-1)
    pts, _ = cv2.projectPoints(np.asarray(points_body, np.float64).reshape(-1, 1, 3),
                               rvec, np.asarray(t, np.float64).reshape(3), np.asarray(K, np.float64), dist)
    return pts.reshape(-1, 2)


def solve_pnp(points_body: np.ndarray, points_2d: np.ndarray, K: np.ndarray,
              dist: np.ndarray | None = None, weights: np.ndarray | None = None,
              min_conf: float = 0.0, reproj_px: float = 8.0,
              min_range: float = 0.5, max_range: float = 100.0):
    """Robust pose from 2D-3D correspondences.

    Drops low-confidence keypoints, runs EPnP+RANSAC, then refines with
    Levenberg-Marquardt on inliers. Solutions outside [min_range, max_range]
    metres along the boresight are rejected (SPEED+ targets are ~2-10 m away).
    Returns (q, t, n_inliers) or None.
    """
    P3 = np.asarray(points_body, np.float64)
    P2 = np.asarray(points_2d, np.float64)
    keep = np.ones(len(P3), bool) if weights is None else np.asarray(weights) >= min_conf
    if keep.sum() < 4:
        return None
    P3, P2 = P3[keep], P2[keep]
    K = np.asarray(K, np.float64)
    dist = np.zeros(5) if dist is None else np.asarray(dist, np.float64).reshape(-1)
    ok, rvec, tvec, inl = cv2.solvePnPRansac(P3, P2, K, dist, flags=cv2.SOLVEPNP_EPNP,
                                             reprojectionError=reproj_px, iterationsCount=200,
                                             confidence=0.999)
    if not ok or inl is None or len(inl) < 4:
        return None
    idx = inl.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(P3[idx], P2[idx], K, dist, rvec, tvec)
    t = tvec.reshape(3)
    if not (min_range < t[2] < max_range):  # physically implausible: behind camera / absurd range
        return None
    R, _ = cv2.Rodrigues(rvec)
    return dcm2quat(R.T), t, int(len(idx))
