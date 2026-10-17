"""Evaluate on HO-Cap, which neither WiLoR nor HaMeR was trained on.

Both models list their training sets in their own configs. WiLoR uses fourteen datasets and
HaMeR ten, and HaMeR's list is a strict subset of WiLoR's, so a dataset absent from WiLoR's is
automatically fair for both. HO-Cap is absent from both, which makes it the first benchmark here
where a good score cannot be explained by the model having seen the frames.

The data also supports things HO-3D could not: two hands per frame, six calibrated static
cameras of the same moment, real depth, and lens distortion coefficients.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2] / "third_party" / "hocap" / "datasets"


def load_intrinsics(serial: str) -> tuple[np.ndarray, np.ndarray]:
    y = yaml.safe_load(open(ROOT / "calibration" / "intrinsics" / f"{serial}.yaml"))
    c = y["color"]
    K = np.array([[c["fx"], 0, c["ppx"]], [0, c["fy"], c["ppy"]], [0, 0, 1]], np.float32)
    return K, np.array(c["coeffs"], np.float32)


def frames(subject: str, seq: str, serial: str, stride: int, n: int):
    """Yield (rgb path, label dict) pairs that exist on disk."""
    lab_dir = ROOT / subject / seq / serial
    img_dir = ROOT / subject / seq / serial
    labels = sorted(lab_dir.glob("label_*.npz"))[::stride][:n]
    for lp in labels:
        idx = lp.stem.split("_")[1]
        for pat in (f"color_{idx}.jpg", f"color_{idx}.png", f"{idx}.jpg"):
            ip = img_dir / pat
            if ip.exists():
                yield ip, np.load(lp, allow_pickle=True)
                break


def main(subject: str, seq: str, serial: str, n: int, stride: int, out: Path,
         methods: set[str], hand_side: str = "left") -> None:
    import json

    import depth_backends as dep
    import hand_backends as hb
    from eval_ho3d import procrustes_align

    K, dist = load_intrinsics(serial)
    print(f"camera {serial}: fx={K[0,0]:.1f} fy={K[1,1]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f}")

    # HO-Cap indexes hands as 0 = right, 1 = left, and a sequence may annotate only one of them.
    # Matching the detector's preference to whichever hand is actually labelled matters: comparing
    # a right-hand prediction against left-hand ground truth is a mirrored comparison, and it
    # silently produced ~33 mm "results" before this was caught.
    det = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer=hand_side)
    depth_model = dep.DepthAnythingV2Metric() if {"depth_lift", "inpaint"} & methods else None
    wf = None
    if "wilor_full" in methods:
        from wilor_full import WiLoRFull
        wf = WiLoRFull()

    recs, lifts, gts, confs = [], [], [], []
    for img_p, lab in frames(subject, seq, serial, stride, n):
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        j3d = lab["hand_joints_3d"]          # (2,21,3): index 0 is the right hand, 1 the left
        want = 0 if hand_side == "right" else 1
        if not (np.isfinite(j3d[want]).all() and not np.allclose(j3d[want], -1)):
            continue
        gt = j3d[want].astype(np.float64)

        hf = det(img)
        if not hf.ok:
            continue
        rec = {"frame": img_p.stem}

        if depth_model is not None:
            z = dep.sample_depth(depth_model(img), hf.uv)
            pts = dep.unproject(hf.uv, z, K)
            s = dep.ADULT_HAND_SPAN_M / max(np.linalg.norm(pts[12] - pts[0]), 1e-6)
            pts = dep.unproject(hf.uv, z * s, K)
            rec["depth_lift"] = dict(
                abs=float(np.mean(np.linalg.norm(pts - gt, axis=1)) * 1000),
                rr=float(np.mean(np.linalg.norm((pts - pts[0]) - (gt - gt[0]), axis=1)) * 1000),
                pa=float(np.mean(np.linalg.norm(procrustes_align(pts, gt) - gt, axis=1)) * 1000))
            lifts.append(pts); gts.append(gt)
            confs.append(hf.kconf if hf.kconf is not None else np.ones(21, np.float32))

        if wf is not None:
            r = wf(img, is_right=(hand_side == "right"))
            if r is not None:
                jr = r["joints_rel"]
                rec["wilor_full"] = dict(
                    abs=float(np.mean(np.linalg.norm(r["joints"] - gt, axis=1)) * 1000),
                    rr=float(np.mean(np.linalg.norm((jr - jr[0]) - (gt - gt[0]), axis=1)) * 1000),
                    pa=float(np.mean(np.linalg.norm(procrustes_align(jr, gt) - gt, axis=1)) * 1000))
        recs.append(rec)

    if "inpaint" in methods and lifts:
        from mano_fit import ManoFitter
        P, C = np.stack(lifts), np.stack(confs)
        res = ManoFitter("../models/mano/MANO_RIGHT.npz").fit_sequence(P, C >= 0.5, iters=250)
        for i, rec in enumerate(r for r in recs if "depth_lift" in r):
            if i >= len(res.landmarks):
                break
            g, p = gts[i], res.landmarks[i]
            rec["inpaint"] = dict(
                abs=float(np.mean(np.linalg.norm(p - g, axis=1)) * 1000),
                rr=float(np.mean(np.linalg.norm((p - p[0]) - (g - g[0]), axis=1)) * 1000),
                pa=float(np.mean(np.linalg.norm(procrustes_align(p, g) - g, axis=1)) * 1000))
        np.savez(out.with_suffix(".inpaint.npz"), landmarks=res.landmarks, gt=np.stack(gts),
                 lifted=P, conf=C)

    print(f"\n{'method':12s} {'frames':>7} {'MPJPE':>10} {'RR-MPJPE':>10} {'PA-MPJPE':>10}")
    print("-" * 52)
    summary = {}
    for m in ("depth_lift", "wilor_full", "inpaint"):
        vals = [r[m] for r in recs if m in r]
        if not vals:
            continue
        summary[m] = {k: float(np.mean([v[k] for v in vals])) for k in ("abs", "rr", "pa")}
        print(f"{m:12s} {len(vals):7d} {summary[m]['abs']:9.1f}mm {summary[m]['rr']:9.1f}mm "
              f"{summary[m]['pa']:9.1f}mm")
    out.write_text(json.dumps({"per_frame": recs, "summary": summary,
                               "note": "HO-Cap: absent from WiLoR's and HaMeR's training sets"},
                              indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--subject", default="subject_1")
    a.add_argument("--seq", default="20231025_165502")
    a.add_argument("--serial", default="037522251142")
    a.add_argument("--n", type=int, default=50)
    a.add_argument("--stride", type=int, default=10)
    a.add_argument("--out", default="../data/out/hocap_compare.json")
    a.add_argument("--methods", default="depth_lift,wilor_full,inpaint")
    a.add_argument("--hand", default="left", choices=["left", "right"],
                   help="which hand this sequence annotates")
    args = a.parse_args()
    main(args.subject, args.seq, args.serial, args.n, args.stride, Path(args.out),
         set(args.methods.split(",")), args.hand)
