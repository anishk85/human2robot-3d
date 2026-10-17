"""Which views carry the reprojection error, and therefore which fix is worth making.

A single RMS number says a calibration is imperfect but not why. Per-view errors, correlated
against the things that plausibly cause them, say where to spend effort: blur, distance, obliquity,
how much of the board was visible, or where in the frame it sat. The last of these is the one that
distinguishes a bad capture from a distortion model that cannot represent this lens.
"""
from __future__ import annotations

import cv2
import numpy as np

from charuco_calib import COLS, DICT, MARKER_MM, ROWS, SQUARE_MM, collect

d = cv2.aruco.getPredefinedDictionary(DICT)
board = cv2.aruco.CharucoBoard((COLS, ROWS), SQUARE_MM / 1000, MARKER_MM / 1000, d)
cs, ids, sharp, size, _ = collect("../../Videos/new_charuco.mp4", board, d, 7, 12, 110)
chess = board.getChessboardCorners()
obj = [chess[i.ravel()].astype(np.float32) for i in ids]
img = [c.reshape(-1, 1, 2).astype(np.float32) for c in cs]
w, h = size

rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj, img, size, None, None)
print(f"{len(cs)} views, overall RMS {rms:.3f} px\n")

per, feats = [], []
for i in range(len(cs)):
    proj, _ = cv2.projectPoints(obj[i], rvecs[i], tvecs[i], K, dist)
    e = np.linalg.norm(proj.reshape(-1, 2) - img[i].reshape(-1, 2), axis=1)
    per.append(float(np.sqrt((e ** 2).mean())))
    q = cs[i].reshape(-1, 2)
    c = q.mean(0)
    feats.append(dict(
        err=per[-1], sharp=float(sharp[i]), n=len(q),
        dist_cm=float(np.linalg.norm(tvecs[i])) * 100,
        tilt=float(np.degrees(np.linalg.norm(rvecs[i]))),
        # how far the board's centre sits from the image centre, as a fraction of the half-diagonal
        ecc=float(np.linalg.norm(c - np.array([w / 2, h / 2])) / np.hypot(w / 2, h / 2)),
        # how much of the frame the board spans; small means far away and poorly localised
        span=float(max(q.max(0) - q.min(0)) / max(w, h)),
    ))
per = np.array(per)
print(f"per-view error: median {np.median(per):.2f}, p90 {np.percentile(per,90):.2f}, "
      f"max {per.max():.2f} px")
worst = per > np.percentile(per, 75)
print(f"the worst quarter of views carries "
      f"{100*(per[worst]**2).sum()/ (per**2).sum():.0f}% of the squared error\n")

print(f"{'factor':12} {'correlation with per-view error':>32}")
print("-" * 48)
for k in ("sharp", "n", "dist_cm", "tilt", "ecc", "span"):
    v = np.array([f[k] for f in feats])
    r = float(np.corrcoef(v, per)[0, 1])
    print(f"{k:12} {r:+32.2f}")

print("\nhow error varies with where the board sat in the frame:")
ecc = np.array([f["ecc"] for f in feats])
for lo, hi, lab in ((0, .33, "centre"), (.33, .66, "mid"), (.66, 2.0, "edge")):
    m = (ecc >= lo) & (ecc < hi)
    if m.sum() > 2:
        print(f"  {lab:7} n={m.sum():3d}  median error {np.median(per[m]):.2f} px")

print("\nhow error varies with distance:")
dc = np.array([f["dist_cm"] for f in feats])
for lo, hi in ((0, 85), (85, 105), (105, 999)):
    m = (dc >= lo) & (dc < hi)
    if m.sum() > 2:
        print(f"  {lo}-{hi} cm  n={m.sum():3d}  median error {np.median(per[m]):.2f} px")

print("\nrecalibrating on progressively cleaner subsets:")
print(f"{'subset':34} {'n':>4} {'rms':>7} {'fx':>8}")
sel_all = list(range(len(cs)))
subsets = {
    "everything": sel_all,
    "drop worst 25% by error": [i for i in sel_all if per[i] <= np.percentile(per, 75)],
    "sharp half only": [i for i in sel_all if sharp[i] >= np.median(sharp)],
    "near-full board (>=30 corners)": [i for i in sel_all if len(cs[i]) >= 30],
    "sharp AND near-full": [i for i in sel_all
                            if sharp[i] >= np.median(sharp) and len(cs[i]) >= 30],
}
for name, sel in subsets.items():
    if len(sel) < 12:
        continue
    r2, K2, _, _, _ = cv2.calibrateCamera([obj[i] for i in sel], [img[i] for i in sel],
                                          size, None, None)
    print(f"{name:34} {len(sel):4d} {r2:7.3f} {K2[0,0]:8.1f}")
