"""Tag coverage across the recorded takes, before any GPU time is spent on them.

The scene tags give camera pose and metric scale; the object tags give object pose, which our own
recordings otherwise lack entirely. Both are cheap to check and decide whether a take is usable, so
this runs first: a take whose tags are occluded for most of its length cannot be scored against
ground truth no matter how good the hand reconstruction is.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

DICT = cv2.aruco.DICT_4X4_50
MIN_AREA = 2000
SCENE_IDS, OBJ_IDS = {0, 1}, {10, 11, 12, 13, 14, 15}


def rotation_of(video: str) -> int:
    import subprocess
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


def survey(video: str, every: int, scale: float) -> dict:
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT),
                                  cv2.aruco.DetectorParameters())
    rot = rotation_of(video)
    code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rot)
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    n, scene, obj, both, ids_seen, sharp = 0, 0, 0, 0, set(), []
    for f in range(0, total, every):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        if code is not None:
            img = cv2.rotate(img, code)
        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sharp.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
        c, i, _ = det.detectMarkers(g)
        seen = set()
        if i is not None:
            for cc, ii in zip(c, i.ravel()):
                if cv2.contourArea(cc.reshape(4, 2).astype(np.float32)) >= MIN_AREA * scale * scale:
                    seen.add(int(ii))
        ids_seen |= seen
        n += 1
        s, o = bool(seen & SCENE_IDS), bool(seen & OBJ_IDS)
        scene += s
        obj += o
        both += (s and o)
    cap.release()
    return dict(frames=n, dur=total / fps, scene=scene, obj=obj, both=both,
                ids=sorted(ids_seen), sharp_med=float(np.median(sharp)) if sharp else 0.0)


def main(folder: str, every: int, scale: float) -> None:
    vids = sorted(p for p in Path(folder).glob("*.mp4") if not p.name.startswith("_"))
    print(f"{len(vids)} takes in {folder}\n")
    print(f"{'take':20} {'dur':>6} {'n':>4} {'scene tag':>10} {'object tag':>11} "
          f"{'both':>6} {'sharp':>7}  ids")
    print("-" * 86)
    rows = {}
    for v in vids:
        r = survey(str(v), every, scale)
        rows[v.name] = r
        pc = lambda k: f"{100*r[k]/max(r['frames'],1):.0f}%"
        print(f"{v.stem:20} {r['dur']:5.0f}s {r['frames']:4d} {pc('scene'):>10} "
              f"{pc('obj'):>11} {pc('both'):>6} {r['sharp_med']:7.0f}  {r['ids']}")
    Path(folder, "survey.json").write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {folder}/survey.json")
    allids = sorted({i for r in rows.values() for i in r["ids"]})
    print(f"tag ids seen anywhere: {allids}")
    print("scene tags are 0-1, object tags 10-15; a take needs the scene tag for metric scale")
    print("and the object tag for object-pose ground truth.")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("folder", nargs="?", default="../../Dataset")
    a.add_argument("--every", type=int, default=15)
    a.add_argument("--scale", type=float, default=0.5)
    args = a.parse_args()
    main(args.folder, args.every, args.scale)
