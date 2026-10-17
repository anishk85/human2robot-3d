"""
Fade everything that is not the work surface.

The clutter in these clips -- bed, cables, the far wall -- carries no
information about the demonstration, and in the 3D visualisation it is the
first thing the eye lands on. Rather than guess at it with a 2D heuristic, use
what the reconstruction already knows: the two 150 mm scene tags define the
table plane, so a rectangle lying ON that plane projects to exactly the region
worth looking at. Everything outside is darkened and desaturated, with a soft
edge so it reads as depth-of-field rather than as a crop.

This is cosmetic. It is applied to the DISPLAY texture only, never to anything
the pipeline measures from.
"""
from __future__ import annotations

import cv2
import numpy as np

ARUCO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
TAG_M = 0.150                 # scene tag side, metres


def detect_scene_tags(gray: np.ndarray, K: np.ndarray, dist: np.ndarray | None,
                      ids_wanted=(0, 1)):
    """Pose of each scene tag in camera coordinates."""
    det = cv2.aruco.ArucoDetector(ARUCO, cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return {}
    d = np.zeros(5) if dist is None else dist
    half = TAG_M / 2.0
    obj = np.array([[-half, half, 0], [half, half, 0],
                    [half, -half, 0], [-half, -half, 0]], np.float32)
    out = {}
    for c, i in zip(corners, ids.flatten()):
        if i not in ids_wanted:
            continue
        ok, rvec, tvec = cv2.solvePnP(obj, c.reshape(4, 2).astype(np.float32), K, d,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            out[int(i)] = (rvec.ravel(), tvec.ravel())
    return out


def table_frame(tags: dict):
    """
    World frame on the table: origin at tag 0, x toward tag 1, z the table normal.

    Same convention as the reconstruction's scene_frame, so the rectangle below
    is expressed in the units the rest of the pipeline already uses.
    """
    if 0 not in tags:
        return None
    R0 = cv2.Rodrigues(tags[0][0])[0]
    o = tags[0][1]
    n = R0[:, 2]
    if 1 in tags:
        n = n + cv2.Rodrigues(tags[1][0])[0][:, 2]
        x = tags[1][1] - o
    else:
        x = R0[:, 0]
    n /= np.linalg.norm(n)
    x = x - n * (x @ n)
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    return np.column_stack([x, y, n]), o


def surface_mask(shape, K, Rt, extent=(-0.10, 0.70, -0.20, 0.22), lift=0.12,
                 feather=0.05):
    """
    Soft mask of the table region, as seen by the camera.

    `extent` is (x0, x1, y0, y1) on the table plane in metres, around tag 0.
    The defaults were tuned on this rig: the camera sits 0.73 m from tag 0, so a
    table-sized rectangle projects to the ENTIRE frame and masks nothing. The
    useful region is roughly the span between the two tags plus a margin.
    `lift` raises the far edge of the quad off the plane so the volume the hand
    actually moves through stays inside the mask -- a flat rectangle clips the
    hand the moment it is raised, which looks worse than no mask at all.
    """
    R, o = Rt
    h, w = shape[:2]
    x0, x1, y0, y1 = extent
    quad = []
    for (x, y, z) in ((x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0),
                      (x0, y0, lift), (x1, y0, lift), (x1, y1, lift), (x0, y1, lift)):
        p = R @ np.array([x, y, z]) + o
        if p[2] <= 1e-6:
            continue
        quad.append([K[0, 0] * p[0] / p[2] + K[0, 2], K[1, 1] * p[1] / p[2] + K[1, 2]])
    if len(quad) < 3:
        return None
    pts = np.array(quad, np.float32)
    hull = cv2.convexHull(pts).astype(np.int32)
    m = np.zeros((h, w), np.float32)
    cv2.fillConvexPoly(m, hull, 1.0)
    k = max(3, int(feather * min(h, w)) | 1)
    return cv2.GaussianBlur(m, (k, k), 0)


def apply(img: np.ndarray, mask: np.ndarray | None, keep=0.11, desat=0.8):
    """Darken and desaturate outside the mask. `keep` is how much light survives."""
    if mask is None:
        return img
    m = mask[:, :, None]
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[:, :, None].astype(np.float32)
    f = img.astype(np.float32)
    outside = (f * (1 - desat) + grey * desat) * keep
    return np.clip(f * m + outside * (1 - m), 0, 255).astype(np.uint8)


def build(img: np.ndarray, K: np.ndarray, dist=None, **kw):
    """One-shot: frame in, masked frame out. Returns the input unchanged if no tags."""
    tags = detect_scene_tags(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), K, dist)
    Rt = table_frame(tags)
    if Rt is None:
        return img, None
    m = surface_mask(img.shape, K, Rt, **kw)
    return apply(img, m), m
