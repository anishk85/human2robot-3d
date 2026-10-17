"""Scene geometry: metric cloud → hand removed → TCP-frame crop → fixed-size sample.

This module is contribution C1 (TCP-frame canonical observation) and C2 (contact latching)
in their monocular form. Both are deliberately backend-agnostic: the same functions run on
predicted depth now and on real RGB-D depth later.
"""
from __future__ import annotations

import cv2
import numpy as np

from depth_backends import unproject


def hand_mask(uv: np.ndarray, shape: tuple[int, int], dilate_px: int) -> np.ndarray:
    """Convex hull of the landmarks, dilated: the pixels we must NOT feed to the policy.

    ActiveGlasses removes hand points from the cloud so the policy never sees the human
    embodiment. Same idea, cheaper: hull instead of a segmentation network.
    """
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    hull = cv2.convexHull(uv.astype(np.int32))
    cv2.fillConvexPoly(m, hull, 255)
    k = np.ones((dilate_px, dilate_px), np.uint8)
    return cv2.dilate(m, k)


def depth_to_cloud(depth: np.ndarray, K: np.ndarray, scale: float = 1.0,
                   drop_mask: np.ndarray | None = None, stride: int = 2) -> np.ndarray:
    """Full-frame cloud in camera metres. `drop_mask` (uint8) pixels are excluded."""
    h, w = depth.shape
    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[vs, us] * scale
    keep = np.isfinite(z) & (z > 1e-3)
    if drop_mask is not None:
        keep &= drop_mask[vs, us] == 0
    uv = np.stack([us[keep], vs[keep]], -1).astype(np.float32)
    return unproject(uv, z[keep].astype(np.float32), K)


def to_tcp_frame(pts: np.ndarray, p_tcp: np.ndarray, R_tcp: np.ndarray) -> np.ndarray:
    """Express points in the TCP frame. This is what makes human and robot observations match:
    at deployment the robot builds the identical crop around its own gripper."""
    return ((pts - p_tcp) @ R_tcp).astype(np.float32)


def crop_sphere(pts: np.ndarray, radius: float) -> np.ndarray:
    return pts[np.linalg.norm(pts, axis=1) <= radius]


def fps_sample(pts: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Farthest-point sampling to a fixed count; pads by repetition when the crop is sparse."""
    if len(pts) == 0:
        return np.zeros((n, 3), np.float32)
    if len(pts) <= n:
        idx = np.concatenate([np.arange(len(pts)),
                              np.random.default_rng(seed).integers(0, len(pts), n - len(pts))])
        return pts[idx]
    rng = np.random.default_rng(seed)
    sel = np.empty(n, np.int64)
    sel[0] = rng.integers(0, len(pts))
    d = np.linalg.norm(pts - pts[sel[0]], axis=1)
    for i in range(1, n):
        sel[i] = int(np.argmax(d))
        d = np.minimum(d, np.linalg.norm(pts - pts[sel[i]], axis=1))
    return pts[sel]


class ContactLatch:
    """C2: freeze the object's geometry into the TCP frame at the moment of contact.

    A single camera cannot see an object once a hand closes around it, so the cloud develops a
    hole exactly when the policy most needs the object's shape. HumanEgo latches the object
    *pose*; we latch the *points*, so the observation keeps the object's geometry through the
    whole transport phase. On release, the latch drops and live points take over again.
    """

    def __init__(self):
        self.latched: np.ndarray | None = None

    def update(self, cloud_tcp: np.ndarray, grasping: bool, n_latch: int = 256) -> np.ndarray:
        if not grasping:
            self.latched = None
            return cloud_tcp
        if self.latched is None:                        # first frame of the grasp: capture
            self.latched = fps_sample(cloud_tcp, n_latch) if len(cloud_tcp) else None
        if self.latched is None:
            return cloud_tcp
        return np.concatenate([cloud_tcp, self.latched], 0) if len(cloud_tcp) else self.latched
