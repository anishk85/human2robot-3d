"""Virtual TCP: the abstraction that makes a bare hand look like a parallel-jaw gripper.

Recipe follows HumanEgo (arXiv 2605.24934):
  position    = midpoint of thumb and index fingertips
  orientation = Gram-Schmidt frame built from MCP joints, *not* fingertips, so the frame does
                not degenerate when the pinch closes
  aperture    = thumb-index distance, normalised and later binarised into a grasp flag

Grasp timing uses aperture minima held over several frames (a contact interval, as in
HOWTransfer) rather than a per-frame threshold, which chatters.
"""
from __future__ import annotations

import numpy as np

from hand_backends import INDEX_MCP, INDEX_TIP, MIDDLE_MCP, PINKY_MCP, THUMB_TIP, WRIST


def orthonormal_frame(pts: np.ndarray) -> np.ndarray:
    """Rotation (3,3) whose columns are palm axes, from index/middle/pinky MCP + wrist."""
    p_idx, p_mid, p_pky, p_wri = pts[INDEX_MCP], pts[MIDDLE_MCP], pts[PINKY_MCP], pts[WRIST]
    x = p_idx - p_pky                      # across the knuckles
    y = p_mid - p_wri                      # along the palm, wrist → middle knuckle
    x /= np.linalg.norm(x) + 1e-9
    y = y - np.dot(y, x) * x               # Gram-Schmidt
    y /= np.linalg.norm(y) + 1e-9
    z = np.cross(x, y)                     # palm normal ≈ approach direction
    return np.stack([x, y, z], axis=1).astype(np.float32)


def rot_to_6d(R: np.ndarray) -> np.ndarray:
    """First two columns; the network-friendly rotation parameterisation DP3 expects."""
    return R[:, :2].T.reshape(6).astype(np.float32)


def six_d_to_rot(v: np.ndarray) -> np.ndarray:
    a, b = v[:3], v[3:]
    x = a / (np.linalg.norm(a) + 1e-9)
    y = b - np.dot(b, x) * x
    y /= np.linalg.norm(y) + 1e-9
    return np.stack([x, y, np.cross(x, y)], axis=1).astype(np.float32)


class OneEuro:
    """Per-channel one-euro filter: kills per-frame recon jitter without lagging fast motion."""

    def __init__(self, freq: float, mincutoff: float = 1.0, beta: float = 0.3, dcutoff: float = 1.0):
        self.freq, self.mincutoff, self.beta, self.dcutoff = freq, mincutoff, beta, dcutoff
        self.x_prev = self.dx_prev = None

    @staticmethod
    def _alpha(cutoff: float, freq: float) -> float:
        tau = 1.0 / (2 * np.pi * cutoff)
        te = 1.0 / freq
        return 1.0 / (1.0 + tau / te)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float32)
        if self.x_prev is None:
            self.x_prev, self.dx_prev = x, np.zeros_like(x)
            return x
        dx = (x - self.x_prev) * self.freq
        a_d = self._alpha(self.dcutoff, self.freq)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.mincutoff + self.beta * np.abs(dx_hat)
        a = np.array([self._alpha(c, self.freq) for c in np.atleast_1d(cutoff)]).reshape(x.shape)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev = x_hat, dx_hat
        return x_hat


def aperture(pts: np.ndarray, d_min: float, d_max: float) -> float:
    d = float(np.linalg.norm(pts[THUMB_TIP] - pts[INDEX_TIP]))
    return float(np.clip((d - d_min) / (d_max - d_min), 0.0, 1.0))


def contact_intervals(ap: np.ndarray, thresh: float, min_frames: int) -> np.ndarray:
    """Binary grasp flag from an aperture series: closed for at least `min_frames`."""
    closed = ap < thresh
    flag = np.zeros_like(closed)
    i = 0
    while i < len(closed):
        if closed[i]:
            j = i
            while j < len(closed) and closed[j]:
                j += 1
            if j - i >= min_frames:
                flag[i:j] = True
            i = j
        else:
            i += 1
    return flag


def tcp_from_hand(pts_cam: np.ndarray, d_min: float, d_max: float) -> tuple[np.ndarray, np.ndarray, float]:
    """(21,3) camera-frame landmarks in metres → (position, rotation, aperture)."""
    p = 0.5 * (pts_cam[THUMB_TIP] + pts_cam[INDEX_TIP])
    R = orthonormal_frame(pts_cam)
    return p.astype(np.float32), R, aperture(pts_cam, d_min, d_max)


def hand_span(pts: np.ndarray) -> float:
    """Wrist → middle fingertip, the quantity we scale-match against the anatomical prior."""
    return float(np.linalg.norm(pts[12] - pts[WRIST]))


def scale_free_aperture(pts: np.ndarray, closed_ratio: float = 0.35,
                        open_ratio: float = 1.30) -> float:
    """Grip opening measured against the hand's own palm width, not in absolute metres.

    The metric version divides by a fixed d_min/d_max in metres, so it inherits every error in
    the hand's estimated scale — and at 1-2% of frame area that estimate swings wildly, which
    made the aperture flip between 0.1 and 1.0 on consecutive frames of real video. Dividing
    the thumb-index distance by the index-to-pinky knuckle span removes scale entirely: both
    distances come from the same hand in the same frame.
    """
    palm = float(np.linalg.norm(pts[INDEX_MCP] - pts[PINKY_MCP]))
    if palm < 1e-6:
        return 1.0
    ratio = float(np.linalg.norm(pts[THUMB_TIP] - pts[INDEX_TIP])) / palm
    return float(np.clip((ratio - closed_ratio) / (open_ratio - closed_ratio), 0.0, 1.0))


# finger chains: (MCP, PIP, DIP, TIP) for index, middle, ring, pinky
FINGER_CHAINS = [(5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]


def finger_curl(pts: np.ndarray) -> float:
    """Mean flexion of the four fingers, 0 when straight and approaching 1 when fully curled.

    Measured as how much shorter the MCP-to-tip straight line is than the finger's own bone
    chain, so it needs no absolute scale. This is the cue a pinch aperture misses: wrapping a
    kettle handle keeps the thumb and index tips far apart while every finger is flexed, so
    thumb-index distance alone reports an open hand throughout a firm power grasp.
    """
    curls = []
    for mcp, pip, dip, tip in FINGER_CHAINS:
        chain = (np.linalg.norm(pts[pip] - pts[mcp]) + np.linalg.norm(pts[dip] - pts[pip])
                 + np.linalg.norm(pts[tip] - pts[dip]))
        if chain < 1e-6:
            continue
        curls.append(1.0 - float(np.linalg.norm(pts[tip] - pts[mcp])) / chain)
    return float(np.mean(curls)) if curls else 0.0


def closure_signal(pts: np.ndarray, closed_ratio: float = 0.35,
                   open_ratio: float = 1.30) -> float:
    """How closed the hand is, covering both pinch and power grasps.

    Takes whichever cue is firing: a pinch shows up as a small thumb-index gap, a power grasp
    as flexed fingers. Either is evidence of a grasp, so we take the maximum rather than an
    average, which would let one cue dilute the other.
    """
    pinch = 1.0 - scale_free_aperture(pts, closed_ratio, open_ratio)
    return float(max(pinch, finger_curl(pts)))
