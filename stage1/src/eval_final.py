"""Final stage-1 evaluation: the hybrid pipeline, scored on what the robot actually consumes.

The pipeline this measures is the one the evidence selected:

    WiLoR detector        2D keypoints in every calibrated view
    triangulation         3D placement by geometry, no depth model and no scale prior
    WiLoR ViT             hand shape, which is more accurate than triangulated shape
    Kabsch                rigid fit of that shape onto the triangulated points
    virtual TCP           position, 6D rotation, aperture, grasp

Aperture is additionally smoothed over time. Its error is per-frame noise on the thumb tip
rather than bias: the mean pinch distance matches ground truth to 0.2 mm, so there is nothing to
recalibrate, but a grasp is a smooth physical process and a short median window should remove
noise the geometry cannot.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import hand_backends as hb
import tcp as tcpmod
import tcp_frames as tf
from multiview import ROOT, load_calib, projection_matrix, rt_from, triangulate
from pnp_pose import place, solve_hand_pose


def kabsch(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cs, cd = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - cs).T @ (dst - cd))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cd - R @ cs


def median_filter(x: np.ndarray, w: int) -> np.ndarray:
    if w < 3 or len(x) < w:
        return x
    half = w // 2
    return np.array([np.median(x[max(0, i - half):i + half + 1]) for i in range(len(x))])


def tcp_of(joints: np.ndarray):
    p, R, _ = tcpmod.tcp_from_hand(joints.astype(np.float32), 0.015, 0.095)
    return p, R, tcpmod.scale_free_aperture(joints.astype(np.float32))


def run_sequence(seq: str, ref: str, side: str, n: int, stride: int, smooth: int):
    Ks, ex = load_calib()
    want = 0 if side == "right" else 1
    base = ROOT / "subject_1" / seq
    cams = [c for c in sorted(p.name for p in base.iterdir() if p.is_dir())
            if c in Ks and c in ex and any((base / c).glob("label_*.npz"))]
    if ref not in cams:
        return None
    det = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer=side)
    from wilor_full import WiLoRFull
    wf = WiLoRFull()
    Rr, tr = rt_from(ex[ref], True)

    gts, hyb, single = [], [], []
    for lp in sorted((base / ref).glob("label_*.npz"))[::stride][:n]:
        idx = lp.stem.split("_")[1]
        gt = np.load(lp, allow_pickle=True)["hand_joints_3d"][want].astype(np.float64)
        if not np.isfinite(gt).all() or np.allclose(gt, -1):
            continue
        uvs, Ps = {}, {}
        for c in cams:
            ip = base / c / f"color_{idx}.jpg"
            if not ip.exists():
                continue
            hf = det(cv2.imread(str(ip)))
            if not hf.ok:
                continue
            Rc, tc = rt_from(ex[c], True)
            uvs[c] = hf.uv.astype(np.float64)
            Ps[c] = projection_matrix(Ks[c], Rc, tc)
        if ref not in uvs or len(uvs) < 2:
            continue
        r = wf(cv2.imread(str(base / ref / f"color_{idx}.jpg")), is_right=(side == "right"))
        if r is None:
            continue
        J = r["joints_rel"].astype(np.float64)

        ks = list(uvs)[:3]
        tri = triangulate([uvs[c] for c in ks], [Ps[c] for c in ks]) @ Rr.T + tr
        R, t = kabsch(J, tri)
        hyb.append(J @ R.T + t)
        gts.append(gt)
        sol = solve_hand_pose(J, uvs[ref], Ks[ref], None)
        single.append(place(J, *sol[:2]) if sol else None)

    if not gts:
        return None
    G = np.stack(gts)
    H = np.stack(hyb)

    ap_gt = np.array([tcp_of(g)[2] for g in G])
    ap_hy = median_filter(np.array([tcp_of(h)[2] for h in H]), smooth)

    out = {}
    for name, P in (("hybrid", H),):
        pos, rot = [], []
        for i in range(len(G)):
            pg, Rg, _ = tcp_of(G[i])
            pp, Rp, _ = tcp_of(P[i])
            pos.append(np.linalg.norm(pp - pg) * 1000)
            rot.append(tf.rot_err_deg(Rp, Rg))
        out[name] = dict(pos=float(np.mean(pos)), pos_med=float(np.median(pos)),
                         rot=float(np.mean(rot)), rot_med=float(np.median(rot)),
                         ap=float(np.mean(np.abs(ap_gt - ap_hy))),
                         joint=float(np.mean(np.linalg.norm(P - G, axis=2)) * 1000), n=len(G))
    # aperture without smoothing, to show what the filter is worth
    ap_raw = np.array([tcp_of(h)[2] for h in H])
    out["hybrid"]["ap_unsmoothed"] = float(np.mean(np.abs(ap_gt - ap_raw)))
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=40)
    a.add_argument("--stride", type=int, default=8)
    a.add_argument("--smooth", type=int, default=5)
    a.add_argument("--out", default="../data/out/final_eval.json")
    args = a.parse_args()

    runs = [("20231025_170231", "105322251564", "right"),
            ("20231025_165502", "037522251142", "left"),
            ("20231025_170105", "037522251142", "right")]
    allr = {}
    for seq, ref, side in runs:
        res = run_sequence(seq, ref, side, args.n, args.stride, args.smooth)
        if res:
            allr[f"{seq} ({side})"] = res
            h = res["hybrid"]
            print(f"{seq} {side:5s}  n={h['n']:3d}  TCP pos {h['pos']:6.1f} mm  "
                  f"rot {h['rot']:5.1f} deg  aperture {h['ap']:.3f} "
                  f"(unsmoothed {h['ap_unsmoothed']:.3f})  joints {h['joint']:.1f} mm")

    if allr:
        H = [v["hybrid"] for v in allr.values()]
        print(f"\n{'MEAN over sequences':28s} TCP pos {np.mean([x['pos'] for x in H]):6.1f} mm  "
              f"rot {np.mean([x['rot'] for x in H]):5.1f} deg  "
              f"aperture {np.mean([x['ap'] for x in H]):.3f}  "
              f"joints {np.mean([x['joint'] for x in H]):.1f} mm")
        Path(args.out).write_text(json.dumps(allr, indent=2))
        print(f"wrote {args.out}")
