"""Tabletop-constrained 6D object fit, replacing the PCA plus ICP fit that failed.

The first attempt aligned the principal axes of the observed cloud with those of the mesh and
refined with ICP. On HO-Cap that produced a 4 mm ICP residual at 155 degrees of rotation error,
which is not a contradiction: the camera looks almost straight down, so the visible surface is
nearly a flat patch of the object's top face. A flat patch has an ill-conditioned third principal
axis and constrains rotation hardly at all, and ICP will happily slide the mesh into any
orientation whose surface locally matches.

What that view does constrain is the two things this module uses instead:

  the table    the object rests on it, which fixes two of the three rotational degrees of freedom
               once the supporting plane is known, leaving only the yaw about the table normal
  the outline  the silhouette seen from above is exactly what distinguishes one yaw from another,
               and it is what ICP on a flat patch is blind to

So the search is a dense sweep over yaw, crossed with the six choices of which mesh axis points
down, scored by how well the projected silhouette covers the mask. ICP then refines only the few
best candidates, and the winner is re-scored by silhouette rather than by residual, because
residual is the metric that was fooled in the first place.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

YAWS = 36
TOPK = 5


def fit_plane(pts: np.ndarray, iters: int = 200, tol: float = 0.01,
              rng: np.random.Generator | None = None) -> tuple[np.ndarray, float] | None:
    """RANSAC plane through the table points. Returns a unit normal and offset, n.x + d = 0."""
    rng = rng or np.random.default_rng(0)
    if len(pts) < 50:
        return None
    best = None
    for _ in range(iters):
        s = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        ln = np.linalg.norm(n)
        if ln < 1e-9:
            continue
        n = n / ln
        d = -float(n @ s[0])
        inl = int(np.sum(np.abs(pts @ n + d) < tol))
        if best is None or inl > best[0]:
            best = (inl, n, d)
    if best is None or best[0] < 50:
        return None
    _, n, d = best
    # refine on the inliers, and orient the normal towards the camera
    m = np.abs(pts @ n + d) < tol
    c = pts[m].mean(0)
    _, _, Vt = np.linalg.svd(pts[m] - c, full_matrices=False)
    n = Vt[2] / np.linalg.norm(Vt[2])
    if n[2] > 0:
        n = -n
    return n, -float(n @ c)


def _axis_frames(n: np.ndarray) -> list[np.ndarray]:
    """Six rotations, one per choice of which mesh axis is the one resting on the table."""
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    world = np.stack([e1, e2, -n], 1)          # mesh -z will be made to point into the table
    out = []
    for ax in range(3):
        for sgn in (1, -1):
            M = np.zeros((3, 3))
            order = [i for i in range(3) if i != ax] + [ax]
            for r, cI in enumerate(order):
                M[r, cI] = 1.0
            M[2] *= sgn
            if np.linalg.det(M) < 0:
                M[0] *= -1
            out.append(world @ M)
    return out


def silhouette(model: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray,
               shape: tuple[int, int], r: int = 3) -> np.ndarray:
    """Approximate the projected outline by splatting vertices and closing the gaps.

    A real rasteriser would be exact, but the mesh is sampled densely enough that splatting plus a
    morphological close gives an outline good enough to rank candidates, which is all it is for.
    """
    P = model @ R.T + t
    P = P[P[:, 2] > 1e-3]
    if len(P) < 10:
        return np.zeros(shape, bool)
    uv = P @ K.T
    uv = (uv[:, :2] / uv[:, 2:3])
    m = np.zeros(shape, np.uint8)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < shape[0])
    if ok.sum() < 10:
        return m.astype(bool)
    u, v = uv[ok, 0].astype(int), uv[ok, 1].astype(int)
    m[v, u] = 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return m.astype(bool)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def trimmed_icp(src: np.ndarray, dst: np.ndarray, R: np.ndarray, t: np.ndarray,
                iters: int = 25, keep: float = 0.75) -> tuple[np.ndarray, np.ndarray, float]:
    tree = cKDTree(dst)
    for _ in range(iters):
        q = (src - t) @ R
        d, j = tree.query(q, k=1)
        n = max(10, int(len(q) * keep))
        sel = np.argsort(d)[:n]
        a, b = src[sel], dst[j[sel]]
        ca, cb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
        R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        t = ca - cb @ R.T
    q = (src - t) @ R
    d, _ = tree.query(q, k=1)
    return R, t, float(np.sort(d)[:max(10, int(len(d) * keep))].mean())


def fit_tabletop(cloud: np.ndarray, model: np.ndarray, mask: np.ndarray, K: np.ndarray,
                 plane: tuple[np.ndarray, float] | None) -> dict:
    """Yaw sweep on the supporting plane, ranked by silhouette, refined by ICP on the best few."""
    shape = mask.shape
    c = cloud.mean(0)
    n = plane[0] if plane is not None else np.array([0.0, 0.0, -1.0])

    cands = []
    for R0 in _axis_frames(n):
        for th in np.linspace(0, 2 * np.pi, YAWS, endpoint=False):
            K_ = np.cos(th) * np.eye(3) + np.sin(th) * np.array(
                [[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]]) + \
                (1 - np.cos(th)) * np.outer(n, n)
            R = K_ @ R0
            t = c - model.mean(0) @ R.T
            if plane is not None:
                # drop the object until its lowest point touches the table
                h = (model @ R.T + t) @ plane[0] + plane[1]
                t = t - plane[0] * float(h.min())
            cands.append((iou(silhouette(model, R, t, K, shape), mask), R, t))

    cands.sort(key=lambda x: -x[0])
    best = None
    for s0, R, t in cands[:TOPK]:
        Ri, ti, res = trimmed_icp(cloud, model, R, t)
        s = iou(silhouette(model, Ri, ti, K, shape), mask)
        # keep the refinement only if it did not hurt the outline, since ICP on a flat patch is
        # exactly what went wrong before
        if s < s0:
            Ri, ti, s = R, t, s0
        if best is None or s > best["iou"]:
            best = dict(R=Ri, t=ti, iou=s, icp_mm=res * 1000)
    return best
