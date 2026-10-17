"""Decompose the TCP rotation error into parts that have different cures.

Four questions, each of which changes what to do next:

1. **Bias or scatter.** Average the error rotation over frames and remove it. If the error
   collapses, it is a fixed convention or calibration offset and costs one constant to fix.
2. **Crop correction.** A square crop taken away from the principal point is viewed along a
   slanted ray, so the network reports the pose the hand would have if centred. Plot the error
   against how far off-axis the crop sits to see whether this explains it.
3. **The single-view floor.** PnP with ground-truth 2D keypoints and ground-truth shape gives the
   best any single-view fit can achieve. The gap from there to our number is input error.
4. **In-plane versus out-of-plane.** Rotation about the viewing axis is well observed, because it
   moves pixels. Tilt out of the image plane moves them far less, especially for something small
   and nearly flat like a hand. If the residual is mostly tilt, no amount of single-view work
   removes it and only a second view or the object's own pose will.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

import hand_backends as hb
import tcp_frames as tf
from crop_correction import apply as crop_apply
from crop_correction import offset_angle_deg
from multiview import ROOT
from pnp_pose import place, solve_hand_pose


def K_of(serial: str) -> np.ndarray:
    c = yaml.safe_load(open(ROOT / "calibration" / "intrinsics" / f"{serial}.yaml"))["color"]
    return np.array([[c["fx"], 0, c["ppx"]], [0, c["fy"], c["ppy"]], [0, 0, 1]], float)


def mean_rotation(Rs: list[np.ndarray]) -> np.ndarray:
    """Chordal mean of a set of rotations: SVD-project their arithmetic mean back onto SO(3)."""
    M = np.mean(np.stack(Rs), 0)
    U, _, Vt = np.linalg.svd(M)
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1.0, 1.0, d]) @ Vt


def angle_of(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def split_axis(R_err: np.ndarray, view_dir: np.ndarray) -> tuple[float, float]:
    """Split an error rotation into the component about the viewing ray and the rest.

    The viewing-axis component is in-plane: it rotates the hand within the image, which the
    network sees directly. The perpendicular component is out-of-plane tilt, which barely changes
    the picture and is therefore weakly observed from one view.
    """
    rvec, _ = cv2.Rodrigues(R_err)
    rvec = rvec.ravel()
    v = view_dir / (np.linalg.norm(view_dir) + 1e-12)
    along = float(np.dot(rvec, v))
    perp = rvec - along * v
    return abs(np.degrees(along)), float(np.degrees(np.linalg.norm(perp)))


def main(seq: str, cam: str, side: str, n: int, stride: int) -> None:
    from wilor_full import WiLoRFull

    K = K_of(cam)
    d = ROOT / "subject_1" / seq / cam
    want = 0 if side == "right" else 1
    det = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer=side)
    wf = WiLoRFull()

    rows = []
    for lp in sorted(d.glob("label_*.npz"))[::stride][:n]:
        idx = lp.stem.split("_")[1]
        ip = d / f"color_{idx}.jpg"
        if not ip.exists():
            continue
        gt = np.load(lp, allow_pickle=True)["hand_joints_3d"][want].astype(float)
        gt2d = np.load(lp, allow_pickle=True)["hand_joints_2d"][want].astype(float)
        if not np.isfinite(gt).all() or np.allclose(gt, -1):
            continue
        img = cv2.imread(str(ip))
        hf = det(img)
        if not hf.ok:
            continue
        r = wf(img, is_right=(side == "right"))
        if r is None:
            continue
        J = r["joints_rel"].astype(float)
        centre = hf.uv.mean(0)
        Rg = tf.frame_three_point(gt)

        variants = {}
        variants["raw"] = tf.frame_three_point(J - J[0] + gt[0])
        Jc = crop_apply(J, centre, K)
        variants["crop"] = tf.frame_three_point(Jc - Jc[0] + gt[0])
        sol = solve_hand_pose(J, hf.uv, K.astype(np.float32), None)
        if sol is not None:
            variants["pnp"] = tf.frame_three_point(place(J, *sol[:2]))
        # the floor: ground-truth shape and ground-truth 2D
        solf = solve_hand_pose(gt - gt.mean(0), gt2d, K.astype(np.float32), None)
        if solf is not None:
            variants["floor"] = tf.frame_three_point(place(gt - gt.mean(0), *solf[:2]))

        rows.append(dict(Rg=Rg, variants=variants, offset=offset_angle_deg(centre, K),
                         view=gt.mean(0) / np.linalg.norm(gt.mean(0))))

    if not rows:
        print("no frames")
        return
    print(f"n={len(rows)} frames, {seq} ({side} hand)\n")

    names = [k for k in ("raw", "crop", "pnp", "floor") if k in rows[0]["variants"]]
    print(f"{'variant':10s} {'error':>8} {'after bias removal':>20} {'in-plane':>10} {'tilt':>8}")
    print("-" * 62)
    for name in names:
        errs = [r["Rg"].T @ r["variants"][name] for r in rows if name in r["variants"]]
        if not errs:
            continue
        ang = [angle_of(E) for E in errs]
        bias = mean_rotation(errs)
        resid = [angle_of(bias.T @ E) for E in errs]
        ip_t = [split_axis(E, r["view"]) for E, r in zip(errs, rows) if name in r["variants"]]
        inplane = np.mean([a for a, _ in ip_t])
        tilt = np.mean([b for _, b in ip_t])
        print(f"{name:10s} {np.mean(ang):6.1f} deg {np.mean(resid):16.1f} deg "
              f"{inplane:8.1f} deg {tilt:6.1f} deg")

    off = np.array([r["offset"] for r in rows])
    for name in ("raw", "crop"):
        if name not in rows[0]["variants"]:
            continue
        e = np.array([angle_of(r["Rg"].T @ r["variants"][name]) for r in rows])
        print(f"\ncorrelation of {name:4s} error with crop offset: {np.corrcoef(off, e)[0, 1]:+.2f}")
    print(f"crop offset: mean {off.mean():.1f} deg, range {off.min():.1f}-{off.max():.1f}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seq", default="20231025_170231")
    a.add_argument("--cam", default="105322251564")
    a.add_argument("--hand", default="right")
    a.add_argument("--n", type=int, default=30)
    a.add_argument("--stride", type=int, default=10)
    args = a.parse_args()
    main(args.seq, args.cam, args.hand, args.n, args.stride)
