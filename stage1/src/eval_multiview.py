"""Multi-view triangulation versus single-view estimation, scored on the TCP the robot consumes.

The single-view ablation established two things: PnP recovers pose essentially exactly when its
inputs are exact (0.5 degrees), and neither the 2D keypoints nor the regressed 3D shape is
individually responsible for the residual error, because fixing either one alone leaves about
9 degrees while fixing both leaves half a degree. They compound.

Triangulation is the natural response. With two or more calibrated views a keypoint's 3D
position follows from geometry alone, so the learned shape prior drops out of the 3D estimate
entirely and independent 2D noise partly averages away. This measures how much that is worth,
and how many cameras are needed to get it, since the answer decides whether our own rig needs a
second camera.

Run:
    python3 eval_multiview.py --seq 20231025_170231 --hand right --n 25
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import hand_backends as hb
import tcp_frames as tf
from multiview import ROOT, load_calib, projection_matrix, rt_from, triangulate
from pnp_pose import place, solve_hand_pose


def hand_of(label_path: Path, want: int) -> np.ndarray | None:
    d = np.load(label_path, allow_pickle=True)["hand_joints_3d"][want].astype(np.float64)
    if not np.isfinite(d).all() or np.allclose(d, -1):
        return None
    return d


def detect_all(img_paths: dict[str, Path], det) -> dict[str, np.ndarray]:
    """2D keypoints per camera, for whichever cameras produced a detection."""
    out = {}
    for serial, p in img_paths.items():
        img = cv2.imread(str(p))
        if img is None:
            continue
        hf = det(img)
        if hf.ok:
            out[serial] = hf.uv.astype(np.float64)
    return out


def main(seq: str, side: str, n: int, stride: int, ref_cam: str, out_path: Path,
         invert: bool) -> None:
    Ks, ex = load_calib()
    want = 0 if side == "right" else 1
    base = ROOT / "subject_1" / seq
    cams = sorted([p.name for p in base.iterdir()
                   if p.is_dir() and p.name in Ks and p.name in ex
                   and any(p.glob("label_*.npz"))])
    if ref_cam not in cams:
        ref_cam = cams[0]
    print(f"sequence {seq}, {side} hand, {len(cams)} calibrated cameras, reference {ref_cam}")

    det = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer=side)
    from wilor_full import WiLoRFull
    wf = WiLoRFull()

    # world -> reference camera, used to bring triangulated points into the frame GT lives in
    Rr, tr = rt_from(ex[ref_cam], invert)

    rows = []
    label_files = sorted((base / ref_cam).glob("label_*.npz"))[::stride][:n]
    for lp in label_files:
        idx = lp.stem.split("_")[1]
        gt = hand_of(lp, want)
        if gt is None:
            continue
        img_paths = {c: base / c / f"color_{idx}.jpg" for c in cams
                     if (base / c / f"color_{idx}.jpg").exists()}
        uvs = detect_all(img_paths, det)
        if ref_cam not in uvs or len(uvs) < 2:
            continue

        gtR = tf.frame_three_point(gt)
        rec = {"frame": idx, "n_views_available": len(uvs)}

        # single view: regressed shape placed by PnP in the reference camera
        img = cv2.imread(str(img_paths[ref_cam]))
        r = wf(img, is_right=(side == "right"))
        if r is not None:
            J = r["joints_rel"].astype(np.float64)
            sol = solve_hand_pose(J, uvs[ref_cam], Ks[ref_cam], None)
            if sol is not None:
                R, t, info = sol
                P = place(J, R, t)
                rec["single_pnp"] = dict(
                    rot=tf.rot_err_deg(tf.frame_three_point(P), gtR),
                    pos=float(np.linalg.norm(P.mean(0) - gt.mean(0)) * 1000),
                    reproj=info["reproj_px"])

        # triangulation, with an increasing number of views
        ordered = [ref_cam] + [c for c in uvs if c != ref_cam]
        for k in (2, 3, 4, 6):
            sel = ordered[:k]
            if len(sel) < k:
                continue
            Ps, pts = [], []
            for c in sel:
                Rc, tc = rt_from(ex[c], invert)
                Ps.append(projection_matrix(Ks[c], Rc, tc))
                pts.append(uvs[c])
            world = triangulate(pts, Ps)
            in_ref = world @ Rr.T + tr           # world -> reference camera
            rec[f"triangulated_{k}view"] = dict(
                rot=tf.rot_err_deg(tf.frame_three_point(in_ref), gtR),
                pos=float(np.linalg.norm(in_ref.mean(0) - gt.mean(0)) * 1000),
                joint=float(np.linalg.norm(in_ref - gt, axis=1).mean() * 1000))
        rows.append(rec)

    keys = ["single_pnp"] + [f"triangulated_{k}view" for k in (2, 3, 4, 6)]
    print(f"\n{len(rows)} frames\n")
    print(f"{'method':24s} {'TCP rotation':>14} {'hand position':>15} {'joint error':>13}")
    print("-" * 70)
    summary = {}
    for k in keys:
        v = [r[k] for r in rows if k in r]
        if not v:
            continue
        summary[k] = {
            "rot": float(np.mean([x["rot"] for x in v])),
            "pos": float(np.mean([x["pos"] for x in v])),
            "joint": float(np.mean([x["joint"] for x in v if "joint" in x])) if "joint" in v[0] else None,
            "n": len(v)}
        j = summary[k]["joint"]
        print(f"{k:24s} {summary[k]['rot']:9.1f} deg {summary[k]['pos']:11.1f} mm "
              f"{(f'{j:9.1f} mm' if j is not None else '            -')}   n={len(v)}")

    out_path.write_text(json.dumps({"per_frame": rows, "summary": summary}, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seq", default="20231025_170231")
    a.add_argument("--hand", default="right", choices=["left", "right"])
    a.add_argument("--ref", default="105322251564")
    a.add_argument("--n", type=int, default=25)
    a.add_argument("--stride", type=int, default=10)
    a.add_argument("--invert", action="store_true",
                   help="set if check_extrinsics.py reports invert=True")
    a.add_argument("--out", default="../data/out/multiview_eval.json")
    args = a.parse_args()
    main(args.seq, args.hand, args.n, args.stride, args.ref, Path(args.out), args.invert)
