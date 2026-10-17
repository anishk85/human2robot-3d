"""Score the pipeline against HO-3D ground truth.

Every number this project has produced so far measures internal consistency: smoothness,
bone-length stability, how often a detector fires. None of it says whether the hand is in the
right place. HO-3D supplies true 3D joints, true MANO parameters and the real camera intrinsics,
so this is the first script here that can report accuracy rather than plausibility.

Four things get measured:

1. **2D landmark error in pixels.** GT joints projected through the real intrinsics, compared
   with the detector's keypoints. This isolates the detector from every downstream stage.
2. **3D joint error in millimetres**, after our monocular depth and scale estimation. This is
   the whole pipeline, and it is the number that decides whether monocular is usable at all.
3. **The cost of guessing intrinsics.** The same 3D evaluation run with the true camera matrix
   and with our f = 0.8 * width fallback, which quantifies an error we have so far only argued
   about.
4. **Scale recovery.** Our per-clip depth scale against the one implied by ground truth.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np

# HO-3D stores MANO joint order with the five fingertips appended. Our pipeline uses the
# MediaPipe layout, so the two must be reconciled before any comparison means anything.
HO3D_TO_MP = [0,                    # wrist
              13, 14, 15, 16,       # thumb: MCP, PIP, DIP, tip
              1, 2, 3, 17,          # index
              4, 5, 6, 18,          # middle
              10, 11, 12, 19,       # ring
              7, 8, 9, 20]          # pinky


def load_gt(meta_path: Path) -> dict:
    with open(meta_path, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    if d.get("handJoints3D") is None:
        return {}
    j = np.asarray(d["handJoints3D"], np.float64)
    if j.shape != (21, 3):
        return {}
    return dict(joints=j[HO3D_TO_MP], K=np.asarray(d["camMat"], np.float64),
                beta=np.asarray(d.get("handBeta", np.zeros(10)), np.float64),
                pose=np.asarray(d.get("handPose", np.zeros(48)), np.float64),
                contact=np.asarray(d.get("handVertContact", np.zeros(778, bool))))


def project(joints: np.ndarray, K: np.ndarray) -> np.ndarray:
    """HO-3D is in an OpenGL-style frame with -Z forward; flip to the usual camera convention."""
    P = joints * np.array([1.0, -1.0, -1.0])
    uv = (K @ P.T).T
    return uv[:, :2] / uv[:, 2:3]


def procrustes_align(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Similarity-align pred onto gt (scale, rotation, translation), the standard PA-MPJPE step."""
    mu_p, mu_g = pred.mean(0), gt.mean(0)
    P, G = pred - mu_p, gt - mu_g
    sp = np.linalg.norm(P) + 1e-12
    U, S, Vt = np.linalg.svd((P / sp).T @ (G / (np.linalg.norm(G) + 1e-12)))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    scale = S.sum() * (np.linalg.norm(G) + 1e-12) / sp
    return (scale * (P @ R.T)) + mu_g


def main(seq_dir: Path, n_frames: int, stride: int, out_json: Path | None) -> None:
    import json

    import depth_backends as dep
    import hand_backends as hb

    metas = sorted((seq_dir / "meta").glob("*.pkl"))
    rgbs = {p.stem: p for p in (seq_dir / "rgb").glob("*.jpg")}
    pairs = [(m, rgbs[m.stem]) for m in metas if m.stem in rgbs][::stride][:n_frames]
    print(f"{len(pairs)} frames from {seq_dir.name}")

    hand = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer="right")
    depth_model = dep.DepthAnythingV2Metric()

    rows = []
    for meta_p, rgb_p in pairs:
        gt = load_gt(meta_p)
        if not gt:
            continue
        img = cv2.imread(str(rgb_p))
        if img is None:
            continue
        hf = hand(img)
        if not hf.ok:
            rows.append(dict(detected=False))
            continue

        gt_uv = project(gt["joints"], gt["K"])
        err2d = np.linalg.norm(hf.uv - gt_uv, axis=1)

        dm = depth_model(img)
        z = dep.sample_depth(dm, hf.uv)
        h, w = img.shape[:2]
        K_guess = dep.intrinsics_from_focal_frac(w, h, 0.8)

        out = dict(detected=True, err2d_mean=float(np.mean(err2d)),
                   err2d_median=float(np.median(err2d)),
                   kconf=float(hf.kconf.mean()) if hf.kconf is not None else 1.0)

        gt_cam = gt["joints"] * np.array([1.0, -1.0, -1.0])       # to camera convention
        for tag, K in (("gtK", gt["K"]), ("guessK", K_guess)):
            pts = dep.unproject(hf.uv, z, K.astype(np.float32))
            # our pipeline fixes scale from the hand-span prior, so apply the same rule here
            span = np.linalg.norm(pts[12] - pts[0])
            s = dep.ADULT_HAND_SPAN_M / span if span > 1e-6 else 1.0
            pts_s = dep.unproject(hf.uv, z * s, K.astype(np.float32))
            out[f"scale_{tag}"] = float(s)
            out[f"err3d_{tag}"] = float(np.mean(np.linalg.norm(pts_s - gt_cam, axis=1)) * 1000)
            out[f"pa_{tag}"] = float(np.mean(np.linalg.norm(
                procrustes_align(pts_s, gt_cam) - gt_cam, axis=1)) * 1000)
        # the scale ground truth actually implies, for comparison with our estimate
        out["gt_span_cm"] = float(np.linalg.norm(gt_cam[12] - gt_cam[0]) * 100)
        rows.append(out)

    det = [r for r in rows if r.get("detected")]
    print(f"\ndetected {len(det)}/{len(rows)} frames ({len(det)/max(1,len(rows))*100:.1f}%)")
    if not det:
        return
    def m(k):
        return float(np.mean([r[k] for r in det]))
    print(f"\n--- detector, against GT projected through the true intrinsics ---")
    print(f"  2D landmark error   mean {m('err2d_mean'):6.2f} px   median {m('err2d_median'):6.2f} px")
    print(f"  mean keypoint conf  {m('kconf'):.3f}")
    print(f"\n--- full monocular 3D, mean per-joint error ---")
    print(f"  with TRUE intrinsics      {m('err3d_gtK'):7.1f} mm   (Procrustes-aligned {m('pa_gtK'):6.1f} mm)")
    print(f"  with f = 0.8*W fallback   {m('err3d_guessK'):7.1f} mm   (Procrustes-aligned {m('pa_guessK'):6.1f} mm)")
    print(f"\n--- scale ---")
    print(f"  GT hand span            {m('gt_span_cm'):5.1f} cm   (our prior assumes 17.6)")
    print(f"  our scale factor, trueK {m('scale_gtK'):5.2f}x")
    print(f"  our scale factor, guess {m('scale_guessK'):5.2f}x")
    if out_json:
        out_json.write_text(json.dumps(rows, indent=2))
        print(f"\nwrote {out_json}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seq", default="../data/ho3d/train/ABF12")
    a.add_argument("--n", type=int, default=120)
    a.add_argument("--stride", type=int, default=5)
    a.add_argument("--json", default=None)
    args = a.parse_args()
    main(Path(args.seq), args.n, args.stride, Path(args.json) if args.json else None)
