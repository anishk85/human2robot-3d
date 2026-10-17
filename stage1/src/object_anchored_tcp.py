"""Carry the TCP frame on the object's pose instead of the hand's, and see which drifts less.

TCP rotation has sat near 9 degrees through every fix tried, and the shared-bias measurement says
the loop cannot help: rotation error does not replicate across videos, so differencing cannot
cancel it. That closes off the correction route and leaves changing where the rotation comes from.

During a stable grasp the hand and the object move as one body, so the object's orientation carries
the same information as the hand's. The object fit now reaches about 12 mm ADD-S, and unlike the
hand it is a rigid shape with a known mesh, which is a far better conditioned estimation problem
than regressing an articulated hand from a crop. If object rotation drifts less than hand rotation,
the TCP frame should ride on the object.

There is an obstacle, and it is the finding from the symmetry check: these objects are 180 degree
symmetric about all three axes, so their estimated rotation is only defined up to a discrete flip.
A single frame cannot resolve that, but a sequence can, by choosing at each frame the symmetry
representative closest to the previous one. The grasp offset between hand and object is estimated
once at grasp onset, from our own estimates and not from ground truth, and then held fixed.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import cv2
import numpy as np
import trimesh
import yaml

import hand_backends as hb
import tcp_frames as tf
from crop_correction import apply as crop_apply
from multiview import ROOT
from object_fit import fit_plane, fit_tabletop, silhouette
from pnp_pose import place, solve_hand_pose

MODELS = ROOT / "models_tmp" / "models"
HAND_ID = 5


def K_of(serial: str) -> np.ndarray:
    c = yaml.safe_load(open(ROOT / "calibration" / "intrinsics" / f"{serial}.yaml"))["color"]
    return np.array([[c["fx"], 0, c["ppx"]], [0, c["fy"], c["ppy"]], [0, 0, 1]], float)


def symmetry_group(v: np.ndarray, tol: float = 0.05) -> list[np.ndarray]:
    """Rotations that map the mesh onto itself to within `tol` of its diagonal."""
    from scipy.spatial import cKDTree
    p = v - v.mean(0)
    tree = cKDTree(p)
    diag = float(np.linalg.norm(p.max(0) - p.min(0)))
    out = [np.eye(3)]
    for ax in np.eye(3):
        for deg in (90, 180, 270):
            th = np.radians(deg)
            Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            R = np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
            if tree.query(p @ R.T, k=1)[0].mean() / diag < tol:
                out.append(R)
    return out


def pick_closest(R: np.ndarray, group: list[np.ndarray], prev: np.ndarray | None) -> np.ndarray:
    """Among symmetry-equivalent rotations, the one nearest the previous frame's choice."""
    if prev is None:
        return R
    best, bd = R, 1e9
    for S in group:
        C = R @ S
        d = np.arccos(np.clip((np.trace(prev.T @ C) - 1) / 2, -1, 1))
        if d < bd:
            best, bd = C, d
    return best


def cloud_from(depth, mask, K, rng, n=1500):
    vs, us = np.nonzero(mask)
    if len(vs) < 200:
        return None
    z = depth[vs, us].astype(float)
    ok = np.isfinite(z) & (z > 0.05) & (z < 3.0)
    if ok.sum() < 200:
        return None
    u, v, zc = us[ok], vs[ok], z[ok]
    c = np.stack([(u - K[0, 2]) / K[0, 0] * zc, (v - K[1, 2]) / K[1, 1] * zc, zc], -1)
    return c[rng.choice(len(c), min(n, len(c)), replace=False)]


def main(seq: str, cam: str, side: str, start: int, n: int, stride: int, min_occ: float) -> None:
    from da3_depth import DA3
    from wilor_full import WiLoRFull

    K = K_of(cam)
    d = ROOT / "subject_1" / seq / cam
    want = 0 if side == "right" else 1
    det = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer=side)
    wf = WiLoRFull()
    da3 = DA3()
    rng = np.random.default_rng(0)
    meshes, groups = {}, {}

    labels = sorted(d.glob("label_*.npz"))[start::stride][:n]
    prev_obj = None
    offset = None
    rows = []
    for lp in labels:
        idx = lp.stem.split("_")[1]
        ip = d / f"color_{idx}.jpg"
        if not ip.exists():
            continue
        z = np.load(lp, allow_pickle=True)
        gt = z["hand_joints_3d"][want].astype(float)
        if not np.isfinite(gt).all() or np.allclose(gt, -1):
            continue
        img = cv2.imread(str(ip))
        seg = z["seg_mask"]
        names = [str(s) for s in z["obj_class_names"]]

        # the grasped object is the one the hand covers most
        best = None
        for oi, nm in enumerate(names):
            if not nm.startswith("G") or not (MODELS / nm).exists():
                continue
            T = z["obj_poses"][oi]
            if not np.isfinite(T).all():
                continue
            if nm not in meshes:
                v = np.asarray(trimesh.load(MODELS / nm / "cleaned_mesh_2000.obj",
                                            process=False, force="mesh").vertices, float)
                meshes[nm] = v
                groups[nm] = symmetry_group(v)
            sil = silhouette(meshes[nm], T[:3, :3], T[:3, 3], K, seg.shape)
            if sil.sum() < 200:
                continue
            occ = ((seg == HAND_ID) & sil).sum() / sil.sum()
            if best is None or occ > best[0]:
                best = (occ, oi, nm, T)
        if best is None or best[0] < min_occ:
            continue
        occ, oi, nm, T = best

        hf = det(img)
        r = wf(img, is_right=(side == "right"))
        if not hf.ok or r is None:
            continue
        J = crop_apply(r["joints_rel"].astype(float), hf.uv.mean(0), K)
        sol = solve_hand_pose(J, hf.uv, K.astype(np.float32), None)
        if sol is None:
            continue
        R_hand = tf.frame_three_point(place(J, *sol[:2]))
        R_gt = tf.frame_three_point(gt)

        dm = np.asarray(da3(img)["depth"]).squeeze()
        if dm.shape != seg.shape:
            dm = cv2.resize(dm, (seg.shape[1], seg.shape[0]))
        plane = fit_plane(cloud_from(dm, seg == 0, K, rng, 4000))
        cl = cloud_from(dm, seg == (oi + 1), K, rng)
        if cl is None:
            continue
        fitres = fit_tabletop(cl, meshes[nm], seg == (oi + 1), K, plane)
        if fitres is None:
            continue
        R_obj = pick_closest(fitres["R"], groups[nm], prev_obj)
        prev_obj = R_obj

        if offset is None:
            # grasp onset: lock the hand-to-object offset from our own estimates
            offset = (R_obj.T @ R_hand, nm)
        if offset[1] != nm:
            continue
        R_anchor = R_obj @ offset[0]

        rows.append(dict(idx=idx, occ=float(occ),
                         hand=tf.rot_err_deg(R_hand, R_gt),
                         anchored=tf.rot_err_deg(R_anchor, R_gt),
                         obj_gt=tf.rot_err_deg(R_obj, T[:3, :3])))
        print(f"  {idx} occ {occ*100:4.0f}%  hand {rows[-1]['hand']:5.1f}  "
              f"object-anchored {rows[-1]['anchored']:5.1f}", flush=True)

    if len(rows) < 4:
        print(f"only {len(rows)} grasp frames, not enough")
        return
    h = np.array([r["hand"] for r in rows])
    a = np.array([r["anchored"] for r in rows])
    print(f"\n{len(rows)} frames in a single grasp, {seq}\n")
    print(f"{'TCP rotation source':28} {'mean':>9} {'median':>9} {'worst':>9}")
    print("-" * 58)
    print(f"{'hand, WiLoR + PnP':28} {h.mean():7.1f}deg {np.median(h):7.1f}deg {h.max():7.1f}deg")
    print(f"{'object, anchored at onset':28} {a.mean():7.1f}deg {np.median(a):7.1f}deg "
          f"{a.max():7.1f}deg")
    print(f"\nobject-anchored wins on {100*np.mean(a<h):.0f}% of frames")
    print("\nThe offset is fixed at grasp onset from our own estimates, so any hand error at that")
    print("one frame is inherited by every later frame; what this compares is drift, not absolute")
    print("accuracy, and a real system would re-estimate the offset whenever the grasp changes.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seq", default="20231025_170231")
    p.add_argument("--cam", default="105322251564")
    p.add_argument("--hand", default="right")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--min-occ", type=float, default=0.05)
    args = p.parse_args()
    main(args.seq, args.cam, args.hand, args.start, args.n, args.stride, args.min_occ)
