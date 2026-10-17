"""
Cache WiLoR hand reconstruction for a clip, so rendering can be re-run cheaply.

Rendering a presentation video takes several attempts to get right, and the
network pass is by far the slowest part of it. Separating them means the look
can be iterated without paying for the reconstruction every time, and it lets
the two GPUs work on different stages of different clips at once.

Both hands are reconstructed where both are present -- the newer takes are
two-handed, and a right-hand-only assumption silently drops half the action.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def rotation_of(video: str) -> int:
    import json
    import subprocess
    try:
        p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream_side_data=rotation",
                            "-of", "json", video], capture_output=True, text=True)
        sd = json.loads(p.stdout).get("streams", [{}])[0].get("side_data_list", [])
        return int(-float(sd[0].get("rotation", 0))) % 360 if sd else 0
    except Exception:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--both-hands", action="store_true", default=True)
    ap.add_argument("--calib", default="../data/own/calib_landscape_flat.json")
    a = ap.parse_args()

    import json
    import hand_backends as hb
    from crop_correction import apply as crop_apply
    from pnp_pose import place, solve_hand_pose
    from wilor_full import WiLoRFull

    # The real focal, not WiLoR's default. Its weak-perspective camera is turned
    # into a metric translation with f, so leaving it at the fallback
    # (FOCAL_LENGTH * max(img)/256) put the hands 60-70 m from the camera and
    # 2 m apart from each other. The mesh shape is unaffected; the placement is
    # entirely wrong.
    K_full = np.array(json.loads(Path(a.calib).read_text())["K"], float)

    # WiLoRFull runs its own detector per call, once per hand, so no separate
    # detector instance is needed here.
    wf = WiLoRFull()
    from ultralytics import YOLO
    yolo = YOLO("../models/wilor_detector.pt")


    def detect_all(y, img, conf=0.25):
        """Every hand in frame. The project's wrapper returns only its tracked
        hand, which drops the second one in these two-handed takes."""
        res = y(img, verbose=False, conf=conf, imgsz=640)[0]
        if res.keypoints is None or len(res.boxes) == 0:
            return []
        got = []
        for i, b in enumerate(res.boxes):
            uv = res.keypoints.xy[i].cpu().numpy().astype(np.float32)
            if uv.shape != (21, 2):
                continue
            lab = str(res.names.get(int(b.cls), "")).lower() or "right"
            got.append((lab, uv, b.xyxy[0].cpu().numpy()))
        return got
    faces = np.asarray(wf.model.mano.faces_tensor.cpu().numpy(), np.int32)

    rot = rotation_of(a.video)
    code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rot)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(a.start * fps))

    out = {"faces": faces, "fps": fps / a.every, "rotation": rot, "scale": a.scale}
    kept, i = 0, 0
    while kept < a.n:
        ok, img = cap.read()
        if not ok:
            break
        if i % a.every:
            i += 1
            continue
        if code is not None:
            img = cv2.rotate(img, code)
        img = cv2.resize(img, None, fx=a.scale, fy=a.scale)
        K = K_full * a.scale
        K[2, 2] = 1.0
        dets = detect_all(yolo, img)
        for side, uv, box in dets:
            r = wf(img, box=box, is_right=(side == "right"))
            if r is None:
                continue
            # Place by PnP against the real intrinsics, NOT by WiLoR's
            # weak-perspective translation. That translation is only as good as
            # the focal assumption behind it: it put the hands 60 m from the
            # camera with WiLoR's default focal and still 2 m apart with ours,
            # where PnP against K recovers the ~70 cm the tags agree with.
            Jr = crop_apply(r["joints_rel"].astype(np.float64), uv.mean(0), K)
            sol = solve_hand_pose(Jr, uv.astype(np.float64), K.astype(np.float32), None)
            if sol is None:
                continue
            R_, t_ = sol[0], sol[1]
            J = place(Jr, R_, t_)
            V = place(r["vertices"].astype(np.float64) - r["joints"].astype(np.float64).mean(0)
                      + Jr.mean(0), R_, t_)
            out[f"{kept:04d}_{side}_v"] = V.astype(np.float32)
            out[f"{kept:04d}_{side}_j"] = J.astype(np.float32)
            out[f"{kept:04d}_{side}_b"] = np.asarray(box, np.float32)
        kept += 1
        i += 1
        if kept % 20 == 0:
            print(f"  {kept} frames", flush=True)

    out["n"] = kept
    out["size"] = np.array(img.shape[:2])
    np.savez_compressed(a.out, **out)
    got = sum(1 for k in out if k.endswith("_right_v"))
    gotl = sum(1 for k in out if k.endswith("_left_v"))
    print(f"wrote {a.out}: {kept} frames, right hand on {got}, left hand on {gotl}")


if __name__ == "__main__":
    main()
