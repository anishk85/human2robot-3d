"""Recover the hand's camera pose by PnP instead of the network's weak-perspective camera.

WiLoR predicts hand shape very accurately (about 6.6 mm Procrustes-aligned) but its global
placement comes from a weak-perspective camera head, and that head is the weak part: measured
against ground truth its orientation is wrong by roughly 21 degrees, and the translation it
implies came out in the tens of metres.

Everything needed to do better is already available. The regressed joints give an accurate 3D
hand in its own frame, the detector gives accurate 2D keypoints, and the dataset gives real
intrinsics. That is exactly a perspective-n-point problem, which is fully constrained and solved
in closed form with RANSAC for robustness. The hand model supplies the shape; PnP supplies where
it is and how it is turned.
"""
from __future__ import annotations

import cv2
import numpy as np


def solve_hand_pose(joints_3d: np.ndarray, uv: np.ndarray, K: np.ndarray,
                    conf: np.ndarray | None = None, conf_thresh: float = 0.5,
                    reproj_err: float = 8.0) -> tuple[np.ndarray, np.ndarray, dict] | None:
    """Fit rotation and translation placing `joints_3d` so it projects onto `uv`.

    Only confident keypoints are used, since a badly placed landmark is worse than a missing one
    for a geometric fit. Returns (R, t, info) with the hand in camera coordinates as R @ X + t.
    """
    obj = np.ascontiguousarray(joints_3d - joints_3d.mean(0), np.float64)
    img = np.ascontiguousarray(uv, np.float64)
    mask = np.ones(len(obj), bool) if conf is None else (conf >= conf_thresh)
    if mask.sum() < 6:
        mask = np.ones(len(obj), bool)

    # SQPnP asserts rather than returning failure when the 3D points are nearly coincident, which
    # happens on frames where the hand reconstruction collapses. Catching that here keeps one bad
    # frame from aborting a whole run, and the caller already handles None.
    if float(np.var(obj[mask], axis=0).sum()) < 1e-10:
        return None
    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj[mask], img[mask], K.astype(np.float64), None,
            reprojectionError=reproj_err, iterationsCount=200,
            flags=cv2.SOLVEPNP_SQPNP)
    except cv2.error:
        return None
    if not ok:
        return None
    # polish the RANSAC solution on its inliers
    if inliers is not None and len(inliers) >= 6:
        sel = inliers.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(obj[mask][sel], img[mask][sel],
                                          K.astype(np.float64), None, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.ravel() - R @ joints_3d.mean(0)     # undo the centring
    proj, _ = cv2.projectPoints(obj[mask], rvec, tvec, K.astype(np.float64), None)
    err = float(np.linalg.norm(proj.reshape(-1, 2) - img[mask], axis=1).mean())
    return R.astype(np.float32), t.astype(np.float32), {
        "reproj_px": err, "n_used": int(mask.sum()),
        "n_inliers": int(len(inliers)) if inliers is not None else int(mask.sum())}


def place(joints_3d: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Apply a PnP solution to put the hand in camera coordinates."""
    return (joints_3d @ R.T) + t
