"""Determine which direction HO-Cap's stored extrinsics map, before trusting them.

Ground-truth joints are stored separately for every camera, so there is a free consistency test:
take camera A's annotation, send it through the calibration into camera B's frame, and compare
with B's own annotation. Only the correct reading of the stored 3x4 matrix reproduces it. This
is the same class of check as the earlier projection-convention test, which caught a 138 px
error that would otherwise have silently corrupted every number.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from multiview import ROOT, load_calib, rt_from  # noqa: E402


def main() -> None:
    Ks, ex = load_calib()
    print(f"cameras with intrinsics: {len(Ks)} | with extrinsics: {len(ex)}")

    seq = "20231025_170231"
    cams = ["105322251564", "117222250549"]
    labels = [sorted((ROOT / "subject_1" / seq / c).glob("label_*.npz")) for c in cams]
    if not all(labels):
        print("missing labels for the chosen cameras")
        return

    errs = {True: [], False: []}
    for k in range(0, min(len(labels[0]), len(labels[1])), 40):
        J = []
        for c in range(2):
            d = np.load(labels[c][k], allow_pickle=True)["hand_joints_3d"][0].astype(np.float64)
            if not np.isfinite(d).all() or np.allclose(d, -1):
                J = []
                break
            J.append(d)
        if len(J) != 2:
            continue
        for invert in (False, True):
            Ra, ta = rt_from(ex[cams[0]], invert)
            Rb, tb = rt_from(ex[cams[1]], invert)
            world = (J[0] - ta) @ Ra            # inverse of X_cam = R @ X_world + t
            pred_b = world @ Rb.T + tb
            errs[invert].append(np.linalg.norm(pred_b - J[1], axis=1).mean() * 1000)

    print()
    for invert, v in errs.items():
        if v:
            print(f"  invert={str(invert):5s}: camera A -> camera B mismatch "
                  f"{np.mean(v):9.1f} mm  (n={len(v)})")
    best = min((k for k in errs if errs[k]), key=lambda k: np.mean(errs[k]), default=None)
    if best is not None:
        print(f"\ncorrect convention: invert={best}  "
              f"(mismatch {np.mean(errs[best]):.1f} mm; a few mm is calibration noise)")


if __name__ == "__main__":
    main()
