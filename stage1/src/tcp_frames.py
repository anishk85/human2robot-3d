"""Alternative definitions of the TCP orientation frame, and a way to score them.

The current frame is a Gram-Schmidt basis built from three landmarks: the index and pinky
knuckles give one axis, the wrist-to-middle-knuckle direction the other. Measured against ground
truth that frame is off by about 27 degrees even when the underlying joints are accurate to
6 mm, which is far too much for grasping. The suspicion is leverage: the palm spans roughly
7 cm, so a few millimetres of error on a single knuckle swings the axis by degrees, and using
only three points means nothing averages that out.

Each alternative below uses more of the hand, so that independent landmark errors partly cancel.
"""
from __future__ import annotations

import numpy as np

from hand_backends import INDEX_MCP, MIDDLE_MCP, PINKY_MCP, WRIST

PALM = [WRIST, INDEX_MCP, MIDDLE_MCP, 13, PINKY_MCP]          # wrist + four knuckles
PALM_EXT = PALM + [1, 2, 6, 10, 14, 18]                       # plus the proximal phalanges


def _orthonormalise(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = x / (np.linalg.norm(x) + 1e-9)
    y = y - np.dot(y, x) * x
    y /= np.linalg.norm(y) + 1e-9
    return np.stack([x, y, np.cross(x, y)], axis=1).astype(np.float32)


def frame_three_point(p: np.ndarray) -> np.ndarray:
    """Current definition: two axes from three landmarks."""
    return _orthonormalise(p[INDEX_MCP] - p[PINKY_MCP], p[MIDDLE_MCP] - p[WRIST])


def frame_palm_plane(p: np.ndarray, ids=PALM) -> np.ndarray:
    """Fit a plane to the palm landmarks; its normal is the approach axis.

    The normal comes from the smallest singular vector of the centred palm points, so every
    palm landmark contributes to it rather than just three.
    """
    P = p[ids] - p[ids].mean(0)
    _, _, Vt = np.linalg.svd(P)
    normal = Vt[2]
    across = p[INDEX_MCP] - p[PINKY_MCP]
    across = across - np.dot(across, normal) * normal
    x = across / (np.linalg.norm(across) + 1e-9)
    y = np.cross(normal, x)
    return np.stack([x, y, normal], axis=1).astype(np.float32)


def frame_palm_plane_ext(p: np.ndarray) -> np.ndarray:
    """Same, over a wider set of palm-adjacent joints."""
    return frame_palm_plane(p, PALM_EXT)


def frame_kabsch(p: np.ndarray, canonical: np.ndarray, ids=PALM) -> np.ndarray:
    """Optimal rigid fit of a canonical palm onto the observed one.

    This is the least-squares answer rather than a hand-picked basis: it uses all palm points and
    weights them equally, which is what we want when each carries independent noise.
    """
    A = canonical[ids] - canonical[ids].mean(0)
    B = p[ids] - p[ids].mean(0)
    H = A.T @ B
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return (Vt.T @ np.diag([1.0, 1.0, d]) @ U.T).astype(np.float32)


def frame_cloud_pca(points: np.ndarray, centre: np.ndarray, radius: float = 0.05) -> np.ndarray | None:
    """Frame from the *surface* geometry near the palm, not from landmarks at all.

    Uses hundreds of measured points instead of five estimated ones. Only usable where a point
    cloud is available, which on the real rig it will be.
    """
    d = np.linalg.norm(points - centre, axis=1)
    sel = points[d <= radius]
    if len(sel) < 30:
        return None
    C = sel - sel.mean(0)
    _, _, Vt = np.linalg.svd(C, full_matrices=False)
    x, normal = Vt[0], Vt[2]
    y = np.cross(normal, x)
    return np.stack([x, y, normal], axis=1).astype(np.float32)


def rot_err_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    c = (np.trace(R1.T @ R2) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
