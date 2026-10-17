"""Multi-view triangulation of hand keypoints across HO-Cap's calibrated cameras.

The single-view ablation showed PnP is exact given exact inputs (0.5 degrees) and that neither
the 2D keypoints nor the regressed 3D shape is individually the bottleneck: fixing either alone
leaves about 9 degrees while fixing both leaves half a degree, so the two error sources compound.

Triangulation attacks both at once. Two or more calibrated views determine a keypoint's 3D
position by geometry alone, so the learned shape prior drops out of the 3D estimate entirely and
independent 2D noise partly averages away. It is also the cheapest fix available to our own rig:
a second camera costs far less than closing a 20 degree orientation error any other way.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2] / "third_party" / "hocap" / "datasets"


def load_calib() -> tuple[dict, dict]:
    """Return per-serial colour intrinsics K, and the stored 3x4 extrinsics."""
    Ks = {}
    for p in (ROOT / "calibration" / "intrinsics").glob("*.yaml"):
        c = yaml.safe_load(open(p))["color"]
        Ks[p.stem] = np.array([[c["fx"], 0, c["ppx"]],
                               [0, c["fy"], c["ppy"]],
                               [0, 0, 1]], np.float64)
    ex = {}
    for p in (ROOT / "calibration" / "extrinsics").glob("*.yaml"):
        for serial, vals in yaml.safe_load(open(p))["extrinsics"].items():
            ex[serial] = np.array(vals, np.float64).reshape(3, 4)
    return Ks, ex


def rt_from(mat34: np.ndarray, invert: bool) -> tuple[np.ndarray, np.ndarray]:
    """Split a stored 3x4 into (R, t), optionally inverting the transform.

    Which direction the file means is not documented here, so `check_extrinsics.py` decides it
    empirically rather than by assumption.
    """
    R, t = mat34[:, :3].copy(), mat34[:, 3].copy()
    if invert:
        R = R.T
        t = -R @ t
    return R, t


def projection_matrix(K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return K @ np.hstack([R, t.reshape(3, 1)])


def triangulate(points2d: list[np.ndarray], Ps: list[np.ndarray]) -> np.ndarray:
    """Direct linear transform over any number of views. `points2d` is a list of (N,2) arrays."""
    n = points2d[0].shape[0]
    out = np.zeros((n, 3))
    for j in range(n):
        A = []
        for uv, P in zip(points2d, Ps):
            u, v = uv[j]
            A.append(u * P[2] - P[0])
            A.append(v * P[2] - P[1])
        _, _, Vt = np.linalg.svd(np.stack(A))
        X = Vt[-1]
        out[j] = X[:3] / X[3]
    return out


def epipolar_consistency(uvs: dict, Ps: dict, ref: str, max_reproj_px: float = 25.0
                         ) -> dict:
    """Keep only views whose keypoints agree with the reference view's hand.

    Per-view argmax picks the most confident box in each camera independently, which is fine
    until two cameras pick *different* hands. Triangulating across that mismatch produces a
    confident, silent nonsense: on one sequence it turned an 11 mm result into 122 mm with no
    error raised anywhere. Here each candidate view is triangulated against the reference alone
    and kept only if the resulting 3D points reproject back into both views sensibly.
    """
    import numpy as np

    keep = {ref: uvs[ref]}
    for c, uv in uvs.items():
        if c == ref:
            continue
        X = triangulate([uvs[ref], uv], [Ps[ref], Ps[c]])
        ok = True
        for cam, pts in ((ref, uvs[ref]), (c, uv)):
            proj = (Ps[cam] @ np.hstack([X, np.ones((len(X), 1))]).T).T
            proj = proj[:, :2] / proj[:, 2:3]
            if np.linalg.norm(proj - pts, axis=1).mean() > max_reproj_px:
                ok = False
                break
        if ok:
            keep[c] = uv
    return keep
