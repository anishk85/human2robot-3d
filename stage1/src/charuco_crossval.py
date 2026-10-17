"""How much should we trust this calibration? Hold-out validation rather than fit error.

Reprojection RMS is a fit statistic: it says how well the model explains the very views used to
estimate it, so it falls when parameters are added and says nothing about whether the result
generalises. For a calibration the question that matters is different -- if I had captured a
different set of poses, would I have got the same camera? That is answerable by splitting the views,
calibrating on one half and measuring reprojection on the other, repeated over random splits.

The spread of fx across splits is the honest uncertainty on the focal length, and it propagates
directly into every metric distance the pipeline reports.
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from charuco_calib import COLS, DICT, MARKER_MM, ROWS, SQUARE_MM, collect


def main(video: str, every: int, min_corners: int, max_views: int, drop_blur: float,
         folds: int) -> None:
    d = cv2.aruco.getPredefinedDictionary(DICT)
    board = cv2.aruco.CharucoBoard((COLS, ROWS), SQUARE_MM / 1000, MARKER_MM / 1000, d)
    cs, ids, sharp, size, _ = collect(video, board, d, every, min_corners, max_views)
    if drop_blur > 0:
        keep = sharp >= np.percentile(sharp, drop_blur)
        cs = [c for c, k in zip(cs, keep) if k]
        ids = [i for i, k in zip(ids, keep) if k]
    chess = board.getChessboardCorners()
    obj = [chess[i.ravel()].astype(np.float32) for i in ids]
    img = [c.reshape(-1, 1, 2).astype(np.float32) for c in cs]
    n = len(cs)
    print(f"{n} views after filtering, frame {size[0]}x{size[1]}\n")

    rng = np.random.default_rng(0)
    rows = []
    for f in range(folds):
        perm = rng.permutation(n)
        tr, te = perm[: n // 2], perm[n // 2:]
        rms_tr, K, dist, _, _ = cv2.calibrateCamera([obj[i] for i in tr], [img[i] for i in tr],
                                                    size, None, None)
        # held-out error: solve only the pose of each unseen view, keeping the intrinsics fixed
        errs = []
        for i in te:
            ok, rv, tv = cv2.solvePnP(obj[i], img[i], K, dist)
            if not ok:
                continue
            proj, _ = cv2.projectPoints(obj[i], rv, tv, K, dist)
            errs.append(np.linalg.norm(proj.reshape(-1, 2) - img[i].reshape(-1, 2), axis=1))
        e = np.concatenate(errs)
        rows.append((rms_tr, float(np.sqrt((e ** 2).mean())), K[0, 0], K[0, 2], K[1, 2],
                     dist.ravel()[0]))

    a = np.array(rows)
    print(f"{'fold':>5} {'fit RMS':>9} {'held-out RMS':>14} {'fx':>9} {'cx':>8} {'k1':>7}")
    print("-" * 56)
    for i, r in enumerate(a):
        print(f"{i:5d} {r[0]:9.3f} {r[1]:14.3f} {r[2]:9.1f} {r[3]:8.1f} {r[5]:+7.3f}")
    print("-" * 56)
    print(f"{'mean':>5} {a[:,0].mean():9.3f} {a[:,1].mean():14.3f} {a[:,2].mean():9.1f} "
          f"{a[:,3].mean():8.1f} {a[:,5].mean():+7.3f}")
    print(f"{'sd':>5} {a[:,0].std():9.3f} {a[:,1].std():14.3f} {a[:,2].std():9.1f} "
          f"{a[:,3].std():8.1f} {a[:,5].std():+7.3f}")

    fx = a[:, 2]
    print(f"\nfocal length across splits: {fx.mean():.0f} +/- {fx.std():.0f} px "
          f"({100*fx.std()/fx.mean():.1f}%)")
    print(f"that is the uncertainty carried into every metric distance: a 1 m reach becomes "
          f"1 m +/- {100*fx.std()/fx.mean():.1f} cm")
    gap = a[:, 1].mean() - a[:, 0].mean()
    print(f"held-out RMS exceeds fit RMS by {gap:+.3f} px"
          + ("  (small gap: the model is not overfitting the views)" if gap < 0.15
             else "  (large gap: the model is fitting noise in the views it saw)"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--every", type=int, default=7)
    p.add_argument("--min-corners", type=int, default=28)
    p.add_argument("--max-views", type=int, default=110)
    p.add_argument("--drop-blur", type=float, default=40.0)
    p.add_argument("--folds", type=int, default=8)
    a = p.parse_args()
    main(a.video, a.every, a.min_corners, a.max_views, a.drop_blur, a.folds)
