"""Eleven 3D keypoints on the Tango spacecraft body frame [m].

Source: tangoPoints.mat from SLAB's SPNv2 repository
(https://github.com/tpark94/spnv2, MIT License, Copyright (c) 2022 SLAB Group).
Points 0-3: top face corners, 4-7: bottom face corners, 8-10: antenna tips.
"""
import numpy as np

TANGO_KEYPOINTS = np.array([
    [-0.37,   -0.385,  0.3215],
    [-0.37,    0.385,  0.3215],
    [ 0.37,    0.385,  0.3215],
    [ 0.37,   -0.385,  0.3215],
    [-0.37,   -0.264,  0.0],
    [-0.37,    0.304,  0.0],
    [ 0.37,    0.304,  0.0],
    [ 0.37,   -0.264,  0.0],
    [-0.5427,  0.4877, 0.2535],
    [ 0.5427,  0.4877, 0.2591],
    [ 0.305,  -0.579,  0.2515],
], dtype=np.float64)

NUM_KEYPOINTS = len(TANGO_KEYPOINTS)
