"""Can monocular depth arbitrate the focal length?

Focal length cannot be recovered from any purely lateral measurement: a tag's recovered depth is
proportional to focal times tag size, and its lateral position divides that by focal again, so the
focal cancels. Only something that measures distance *along the viewing direction* can settle it.

The tag's depth from solvePnP is proportional to the focal, with tag size now confirmed at 150 mm.
Depth Anything 3 estimates the same surface independently. Where the two agree is the focal length
implied by DA3.

The caveat is that DA3's own absolute scale is not above suspicion -- on HO-Cap its raw output gave
195 mm ADD against 101 mm once rescaled to a real sensor -- so this is only informative if DA3 is
self-consistent across frames and across the two tags, which is reported alongside.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

TAG_MM = 150.0
OBJ = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], float) * (TAG_MM / 2000.0)


def main(video: str, calib: str, n: int, every: int) -> None:
    from da3_depth import DA3

    cal = json.loads(Path(calib).read_text())["landscape_3840x2160"]
    K = np.array(cal["K"], float)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                  cv2.aruco.DetectorParameters())
    da3 = DA3()
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    rows = []
    for f in range(0, total, every):
        if len(rows) >= n:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        c, i, _ = det.detectMarkers(g)
        if i is None:
            continue
        dm = np.asarray(da3(img)["depth"]).squeeze()
        if dm.shape != g.shape:
            dm = cv2.resize(dm, (g.shape[1], g.shape[0]))
        for cc, ii in zip(c, i.ravel()):
            ii = int(ii)
            q = cc.reshape(4, 2).astype(np.float64)
            if ii not in (0, 1) or cv2.contourArea(q.astype(np.float32)) < 4000:
                continue
            okp, rv, tv = cv2.solvePnP(OBJ, q, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not okp:
                continue
            m = np.zeros(g.shape, np.uint8)
            cv2.fillPoly(m, [q.astype(np.int32)], 255)
            # erode so the sample avoids the tag's edge, where depth bleeds onto the table
            m = cv2.erode(m, np.ones((21, 21), np.uint8))
            vals = dm[m > 0]
            vals = vals[np.isfinite(vals) & (vals > 0.05) & (vals < 5)]
            if len(vals) < 200:
                continue
            rows.append(dict(frame=f, tag=ii, z_pnp=float(np.linalg.norm(tv)),
                             z_da3=float(np.median(vals))))
    cap.release()
    if len(rows) < 4:
        print("too few samples")
        return

    zp = np.array([r["z_pnp"] for r in rows])
    zd = np.array([r["z_da3"] for r in rows])
    ratio = zd / zp
    print(f"{len(rows)} tag observations over {len({r['frame'] for r in rows})} frames\n")
    print(f"{'tag':>4} {'n':>4} {'PnP depth cm':>13} {'DA3 depth cm':>13} {'DA3/PnP':>9}")
    print("-" * 48)
    for t in (0, 1):
        s = [r for r in rows if r["tag"] == t]
        if not s:
            continue
        a = np.array([r["z_pnp"] for r in s]) * 100
        b = np.array([r["z_da3"] for r in s]) * 100
        print(f"{t:>4} {len(s):4d} {a.mean():11.1f} {b.mean():11.1f} {np.mean(b/a):9.3f}")
    print("-" * 48)
    print(f"{'all':>4} {len(rows):4d} {zp.mean()*100:11.1f} {zd.mean()*100:11.1f} "
          f"{ratio.mean():9.3f}")
    print(f"\nratio spread: sd {ratio.std():.3f} ({100*ratio.std()/ratio.mean():.1f}%)")
    fx = K[0, 0]
    print(f"\nif DA3 is taken as truth, focal would be {fx:.0f} x {ratio.mean():.3f} = "
          f"{fx*ratio.mean():.0f} px")
    print(f"  ChArUco measured {fx:.0f};  SfM/VGGT said 3685")
    print("\nTreat this as evidence only if the ratio is consistent across tags and frames;")
    print("a spread above a few percent means DA3 is not arbitrating anything.")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--video", default="../../Dataset/pickplace_cardbox_take01.mp4")
    a.add_argument("--calib", default="../../runs/cardbox/inputs/calib_CHOSEN.json")
    a.add_argument("--n", type=int, default=24)
    a.add_argument("--every", type=int, default=40)
    args = a.parse_args()
    main(args.video, args.calib, args.n, args.every)
