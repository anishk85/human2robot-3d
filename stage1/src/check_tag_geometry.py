"""Are the two table tags recovered as coplanar? A direct test of the camera matrix.

Both scene tags lie flat on the same table, so their surface normals must be parallel and their
separation constant. Neither fact is used anywhere in the calibration, which makes them an
independent check: a wrong camera matrix tilts the recovered normals against each other, and a
wrong focal length makes the separation drift with distance.

The test is run four ways, because two different things can be wrong. The frame can be fed in the
wrong orientation relative to the matrix, and the distortion coefficients can be worse than no
distortion at all -- the second is a real possibility when the calibration board never reached the
frame corners, since distortion is only observable there.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

DICT = cv2.aruco.DICT_4X4_50
SCENE = (0, 1)
MIN_AREA = 4000


def square(mm):
    return np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], float) * (mm / 2000.0)


def rotation_of(video):
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                              "-show_entries", "stream_tags=rotate", "-of", "json", video],
                             capture_output=True, text=True, timeout=60).stdout
        for st in json.loads(out).get("streams", []):
            r = st.get("tags", {}).get("rotate")
            if r is not None:
                return int(float(r)) % 360
    except Exception:
        pass
    return 0


def landscape_K(K):
    """The same camera written for the unrotated frame: a 90 degree clockwise rotation of the
    image swaps the axes, so fx<->fy and the principal point swaps with it."""
    return np.array([[K[1, 1], 0, K[1, 2]],
                     [0, K[0, 0], K[0, 2]],
                     [0, 0, 1.0]])


def run(video, K_port, dist, tag_mm, every, limit):
    rot = rotation_of(video)
    code = {90: cv2.ROTATE_90_CLOCKWISE}.get(rot)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT),
                                  cv2.aruco.DetectorParameters())
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    K_land = landscape_K(K_port)
    modes = {"portrait K, dist": (True, K_port, dist),
             "portrait K, no dist": (True, K_port, None),
             "landscape K, dist": (False, K_land, dist),
             "landscape K, no dist": (False, K_land, None)}
    acc = {k: ([], []) for k in modes}
    n = 0
    for f in range(0, total, every):
        if n >= limit:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, raw = cap.read()
        if not ok:
            break
        for name, (upright, K, d) in modes.items():
            img = cv2.rotate(raw, code) if (upright and code) else raw
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            c, i, _ = det.detectMarkers(g)
            if i is None:
                continue
            poses = {}
            for cc, ii in zip(c, i.ravel()):
                ii = int(ii)
                q = cc.reshape(4, 2).astype(np.float64)
                if ii not in SCENE or cv2.contourArea(q.astype(np.float32)) < MIN_AREA:
                    continue
                okp, rv, tv = cv2.solvePnP(square(tag_mm), q, K, d,
                                           flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if okp:
                    poses[ii] = (cv2.Rodrigues(rv)[0], tv.ravel())
            if len(poses) == 2:
                (R0, t0), (R1, t1) = poses[0], poses[1]
                ang = np.degrees(np.arccos(np.clip(abs(float(R0[:, 2] @ R1[:, 2])), -1, 1)))
                acc[name][0].append(ang)
                acc[name][1].append(float(np.linalg.norm(t0 - t1)) * 100)
        n += 1
    cap.release()
    return acc


def main(folder, calib, tag_mm, every, limit):
    cal = json.loads(Path(calib).read_text())
    K = np.array(cal["K"], float)
    dist = np.array(cal["dist"], float) if cal.get("dist") else None
    print(f"K from {Path(calib).name}: fx {K[0,0]:.0f} fy {K[1,1]:.0f} "
          f"cx {K[0,2]:.0f} cy {K[1,2]:.0f}")
    print(f"tag side {tag_mm:.0f} mm\n")
    print("angle between the two tag normals -- both lie flat on one table, so 0 is correct\n")
    hdr = ["portrait K, dist", "portrait K, no dist", "landscape K, dist", "landscape K, no dist"]
    print(f"{'take':26} " + " ".join(f"{h:>21}" for h in hdr))
    print("-" * 114)
    for v in sorted(Path(folder).glob("pickplace_*.mp4")):
        acc = run(str(v), K, dist, tag_mm, every, limit)
        cells = []
        for h in hdr:
            a, s = acc[h]
            cells.append(f"{np.median(a):6.2f}d {np.median(s):5.1f}cm" if a else "        --   ")
        print(f"{v.stem:26} " + " ".join(f"{c:>21}" for c in cells))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("folder", nargs="?", default="../../Dataset")
    a.add_argument("--calib", default="../data/own/charuco_realme_v3.json")
    a.add_argument("--tag-mm", type=float, default=150.0)
    a.add_argument("--every", type=int, default=20)
    a.add_argument("--limit", type=int, default=25)
    args = a.parse_args()
    main(args.folder, args.calib, args.tag_mm, args.every, args.limit)
