"""Compare three ways of getting 3D hand joints, on identical HO-3D frames.

All methods see the same images, the same frames, and are scored against the same ground truth,
so the differences are the methods and nothing else.

  depth_lift : WiLoR detector 2D keypoints, unprojected through a monocular metric depth map.
               This is what the pipeline has been doing.
  wilor_full : WiLoR's ViT regressing MANO parameters, giving 3D directly with no depth model.
  inpaint    : depth_lift, then MANO fitted to the confident joints so the occluded ones come
               from the model rather than from the detector's guess.

Metrics follow the hand-pose literature so the numbers mean something outside this project:

  MPJPE      absolute mean per-joint error. Requires correct global placement, which monocular
             methods generally do not have.
  RR-MPJPE   root-relative: wrist aligned first. Measures the pose independent of where the
             hand is in space, which is what a policy conditioned on a gripper frame cares about.
  PA-MPJPE   Procrustes-aligned: scale, rotation and translation removed. The standard headline
             number, and the one comparable with published results.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from eval_ho3d import load_gt, procrustes_align, project


def rr(pred: np.ndarray, gt: np.ndarray) -> float:
    """Root-relative error: align the wrist, then measure."""
    return float(np.mean(np.linalg.norm((pred - pred[0]) - (gt - gt[0]), axis=1)) * 1000)


def pa(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.mean(np.linalg.norm(procrustes_align(pred, gt) - gt, axis=1)) * 1000)


def absolute(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.mean(np.linalg.norm(pred - gt, axis=1)) * 1000)


def main(seq: Path, n: int, stride: int, out_json: Path, methods: set[str]) -> None:
    import depth_backends as dep
    import hand_backends as hb

    metas = sorted((seq / "meta").glob("*.pkl"))
    rgbs = {p.stem: p for p in (seq / "rgb").glob("*.jpg")}
    pairs = [(m, rgbs[m.stem]) for m in metas if m.stem in rgbs][::stride][:n]
    print(f"{len(pairs)} frames from {seq.name}; methods: {sorted(methods)}")

    det = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer="right")
    depth_model = dep.DepthAnythingV2Metric() if {"depth_lift", "inpaint"} & methods else None
    wilor_full = None
    if "wilor_full" in methods:
        from wilor_full import WiLoRFull
        wilor_full = WiLoRFull()
    hamer = None
    if "hamer" in methods:
        from hamer_runner import HaMeRRunner
        hamer = HaMeRRunner()

    recs = []
    lifted, confs, gts = [], [], []
    for meta_p, rgb_p in pairs:
        gt = load_gt(meta_p)
        img = cv2.imread(str(rgb_p))
        if not gt or img is None:
            continue
        gt_cam = gt["joints"] * np.array([1.0, -1.0, -1.0])
        K = gt["K"].astype(np.float32)

        hf = det(img)
        if not hf.ok:
            continue
        rec = {"frame": meta_p.stem}

        if depth_model is not None:
            dm = depth_model(img)
            z = dep.sample_depth(dm, hf.uv)
            pts = dep.unproject(hf.uv, z, K)
            span = np.linalg.norm(pts[12] - pts[0])
            s = dep.ADULT_HAND_SPAN_M / max(span, 1e-6)
            pts = dep.unproject(hf.uv, z * s, K)
            rec["depth_lift"] = dict(abs=absolute(pts, gt_cam), rr=rr(pts, gt_cam),
                                     pa=pa(pts, gt_cam))
            lifted.append(pts)
            confs.append(hf.kconf if hf.kconf is not None else np.ones(21, np.float32))
            gts.append(gt_cam)

        if wilor_full is not None:
            r = wilor_full(img, box=hf.uv_box if hasattr(hf, "uv_box") else None)
            if r is not None:
                jw = r["joints_rel"]
                rec["wilor_full"] = dict(abs=absolute(r["joints"], gt_cam),
                                         rr=rr(jw, gt_cam), pa=pa(jw, gt_cam))

        if hamer is not None:
            r = hamer(img)
            if r is not None:
                jh = r["joints_rel"]
                rec["hamer"] = dict(abs=absolute(r["joints"], gt_cam),
                                    rr=rr(jh, gt_cam), pa=pa(jh, gt_cam))
        recs.append(rec)

    # inpainting runs over the whole sequence at once, since it fits one hand shape per subject
    if "inpaint" in methods and lifted:
        from mano_fit import ManoFitter
        P = np.stack(lifted)
        C = np.stack(confs)
        vis = C >= 0.5
        fitter = ManoFitter("../models/mano/MANO_RIGHT.npz")
        res = fitter.fit_sequence(P, vis, iters=250)
        for i, rec in enumerate(r for r in recs if "depth_lift" in r):
            if i >= len(res.landmarks):
                break
            rec["inpaint"] = dict(abs=absolute(res.landmarks[i], gts[i]),
                                  rr=rr(res.landmarks[i], gts[i]),
                                  pa=pa(res.landmarks[i], gts[i]))
        np.savez(out_json.with_suffix(".inpaint.npz"), landmarks=res.landmarks,
                 inferred=res.inferred, betas=res.betas, gt=np.stack(gts), lifted=P, conf=C)

    print(f"\n{'method':12s} {'frames':>7} {'MPJPE':>10} {'RR-MPJPE':>10} {'PA-MPJPE':>10}")
    print("-" * 52)
    summary = {}
    for m in ("depth_lift", "wilor_full", "hamer", "inpaint"):
        vals = [r[m] for r in recs if m in r]
        if not vals:
            continue
        summary[m] = {k: float(np.mean([v[k] for v in vals])) for k in ("abs", "rr", "pa")}
        print(f"{m:12s} {len(vals):7d} {summary[m]['abs']:9.1f}mm {summary[m]['rr']:9.1f}mm "
              f"{summary[m]['pa']:9.1f}mm")
    out_json.write_text(json.dumps({"per_frame": recs, "summary": summary}, indent=2))
    print(f"\nwrote {out_json}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seq", default="../data/ho3d/train/ABF12")
    a.add_argument("--n", type=int, default=60)
    a.add_argument("--stride", type=int, default=8)
    a.add_argument("--out", default="../data/out/compare.json")
    a.add_argument("--methods", default="depth_lift,wilor_full,inpaint")
    args = a.parse_args()
    main(Path(args.seq), args.n, args.stride, Path(args.out), set(args.methods.split(",")))
