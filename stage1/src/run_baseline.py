"""The stage-1 baseline on our own recordings, with every detection drawn and saved.

This is the chain validated on HO-Cap, run unchanged on the new footage: hand detector, WiLoR ViT-H
for the MANO joints, crop correction to remove the rotation an off-centre crop induces, PnP to
place the hand in the camera, then the virtual TCP. Alongside it the ArUco tags give camera pose
from the scene tag and object pose from the tags stuck to the objects.

There is no ground truth here, so the report is about self-consistency rather than accuracy: how
often the hand is found, how steady the reconstructed hand's own bone lengths are, how smooth the
TCP path is, and how much of each take has the scene tag needed for metric scale.

Every sampled frame is written out with its detections drawn, because the failures that matter are
the ones that look fine in aggregate: a skeleton snapped to the object instead of the hand, a tag
decoded off a texture, a hand found but placed at the wrong depth.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

import hand_backends as hb
from crop_correction import apply as crop_apply
from pnp_pose import place, solve_hand_pose
from tcp import scale_free_aperture, tcp_from_hand

TAG_DICT = cv2.aruco.DICT_4X4_50
SCENE_IDS, OBJ_IDS = {0, 1}, {10, 11, 12, 13, 14, 15}
SCENE_MM, OBJ_MM = 150.0, 40.0          # measured sizes; see RECORDING_GUIDE
MIN_AREA = 2000
BONES = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),(10,11),(11,12),
         (0,13),(13,14),(14,15),(15,16),(0,17),(17,18),(18,19),(19,20)]


def square(mm: float) -> np.ndarray:
    return np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], float) * (mm / 2000.0)


def rotation_of(video: str) -> int:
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


def draw_axes(img, R, t, K, dist, length):
    pts = np.float32([[0, 0, 0], [length, 0, 0], [0, length, 0], [0, 0, length]])
    rv, _ = cv2.Rodrigues(R)
    p, _ = cv2.projectPoints(pts, rv, t.reshape(3, 1), K, dist)
    p = p.reshape(-1, 2).astype(int)
    for i, col in enumerate(((0, 0, 255), (0, 255, 0), (255, 0, 0)), start=1):
        cv2.line(img, tuple(p[0]), tuple(p[i]), col, 3, cv2.LINE_AA)


def main(folder: str, calib: Path, every: int, scale: float, limit: int,
         only: set[str] | None = None) -> None:
    from wilor_full import WiLoRFull

    cal = json.loads(calib.read_text())
    K_full = np.array(cal["K"], float)
    dist = np.array(cal.get("dist", []), float) if cal.get("dist") else None
    print(f"calibration {calib.name}: fx {K_full[0,0]:.0f}, "
          f"{'with' if dist is not None else 'no'} distortion\n")

    det = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer="right")
    wf = WiLoRFull()
    adet = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(TAG_DICT),
                                   cv2.aruco.DetectorParameters())

    vids = sorted(p for p in Path(folder).glob("*.mp4") if not p.name.startswith("_"))
    if only:
        vids = [v for v in vids if v.stem in only]
    summary = {}
    for vp in vids:
        outdir = Path(folder) / f"{vp.stem}_baseline"
        outdir.mkdir(exist_ok=True)
        rot = rotation_of(str(vp))
        code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rot)
        cap = cv2.VideoCapture(str(vp))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        K = K_full * scale
        K[2, 2] = 1.0
        rows, n = [], 0
        for f in range(0, total, every):
            if n >= limit:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if not ok:
                continue
            if code is not None:
                img = cv2.rotate(img, code)
            img = cv2.resize(img, None, fx=scale, fy=scale)
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            vis = img.copy()
            rec = dict(frame=f, t=round(f / fps, 2))

            # --- tags: camera pose from the scene tag, object pose from the object tags
            c, i, _ = adet.detectMarkers(g)
            seen = []
            if i is not None:
                for cc, ii in zip(c, i.ravel()):
                    q = cc.reshape(4, 2).astype(np.float64)
                    if cv2.contourArea(q.astype(np.float32)) < MIN_AREA * scale * scale:
                        continue
                    ii = int(ii)
                    if ii not in SCENE_IDS and ii not in OBJ_IDS:
                        continue          # anything else is a texture decoding as a marker
                    mm = SCENE_MM if ii in SCENE_IDS else OBJ_MM
                    okp, rv, tv = cv2.solvePnP(square(mm), q, K, dist,
                                               flags=cv2.SOLVEPNP_IPPE_SQUARE)
                    if not okp:
                        continue
                    seen.append(ii)
                    R = cv2.Rodrigues(rv)[0]
                    col = (0, 215, 255) if ii in SCENE_IDS else (255, 120, 0)
                    cv2.polylines(vis, [q.astype(int)], True, col, 3)
                    cv2.putText(vis, f"id{ii}", tuple(q[0].astype(int)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
                    draw_axes(vis, R, tv.ravel(), K, dist, mm / 2000.0)
                    rec.setdefault("tags", {})[str(ii)] = dict(
                        t=tv.ravel().tolist(), dist_cm=float(np.linalg.norm(tv)) * 100)
            rec["scene_tag"] = bool(set(seen) & SCENE_IDS)
            rec["obj_tag"] = bool(set(seen) & OBJ_IDS)

            # --- hand
            hf = det(img)
            r = wf(img, is_right=True) if hf.ok else None
            if hf.ok and r is not None:
                J = crop_apply(r["joints_rel"].astype(np.float64), hf.uv.mean(0), K)
                uv = hf.uv.astype(np.float64)
                if dist is not None:
                    uv = cv2.undistortPoints(uv.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
                sol = solve_hand_pose(J, uv, K.astype(np.float32), None)
                if sol is not None:
                    P = place(J, *sol[:2])
                    p_tcp, R_tcp, _ = tcp_from_hand(P.astype(np.float32), 0.015, 0.095)
                    ap = scale_free_aperture(P.astype(np.float32))
                    for a, b in BONES:
                        cv2.line(vis, tuple(hf.uv[a].astype(int)), tuple(hf.uv[b].astype(int)),
                                 (60, 220, 60), 2, cv2.LINE_AA)
                    for u, v in hf.uv.astype(int):
                        cv2.circle(vis, (u, v), 4, (255, 255, 255), -1)
                    draw_axes(vis, R_tcp, p_tcp, K, dist, 0.05)
                    rec.update(hand=True, tcp=p_tcp.tolist(), ap=float(ap),
                               joints=P.tolist(), depth_cm=float(p_tcp[2]) * 100)
                else:
                    rec["hand"] = False
            else:
                rec["hand"] = False

            lbl = (f"t={rec['t']:5.1f}s  hand={'Y' if rec.get('hand') else 'N'}  "
                   f"tags={seen if seen else 'none'}")
            if rec.get("hand"):
                lbl += f"  ap={rec['ap']:.2f}  depth={rec['depth_cm']:.0f}cm"
            bar = np.full((38, vis.shape[1], 3), 20, np.uint8)
            cv2.putText(bar, lbl, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (240, 240, 240), 1, cv2.LINE_AA)
            cv2.imwrite(str(outdir / f"{int(rec['t']*10):05d}.jpg"), np.vstack([bar, vis]),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            rows.append(rec)
            n += 1
        cap.release()

        good = [r for r in rows if r.get("hand")]
        s = dict(frames=len(rows), hand=len(good),
                 scene_tag=sum(r["scene_tag"] for r in rows),
                 obj_tag=sum(r["obj_tag"] for r in rows))
        if len(good) >= 3:
            Jall = np.array([r["joints"] for r in good])
            cvs = [float(np.std(np.linalg.norm(Jall[:, a] - Jall[:, b], axis=1)) /
                         max(np.mean(np.linalg.norm(Jall[:, a] - Jall[:, b], axis=1)), 1e-9))
                   for a, b in BONES]
            Pp = np.array([r["tcp"] for r in good])
            step = np.linalg.norm(np.diff(Pp, axis=0), axis=1) * 1000
            palm = np.linalg.norm(Jall[:, 5] - Jall[:, 17], axis=1) * 1000
            s.update(bone_cv=float(np.mean(cvs)), tcp_step_med_mm=float(np.median(step)),
                     palm_mm=float(palm.mean()), palm_sd_mm=float(palm.std()),
                     ap_min=float(min(r["ap"] for r in good)),
                     ap_max=float(max(r["ap"] for r in good)))
        (outdir / "frames.json").write_text(json.dumps(rows, indent=2))
        summary[vp.stem] = s
        print(f"{vp.stem:16} hand {s['hand']:3d}/{s['frames']:3d}  "
              f"scene {s['scene_tag']:3d}  obj {s['obj_tag']:3d}"
              + (f"  boneCV {s['bone_cv']*100:4.1f}%  step {s['tcp_step_med_mm']:5.0f}mm  "
                 f"palm {s['palm_mm']:.0f}+/-{s['palm_sd_mm']:.0f}mm" if "bone_cv" in s else ""),
              flush=True)

    sp = Path(folder, "baseline_summary.json")
    prev = json.loads(sp.read_text()) if sp.exists() else {}
    prev.update(summary)
    sp.write_text(json.dumps(prev, indent=2))
    print(f"\nwrote {folder}/baseline_summary.json and one *_baseline/ folder per take")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("folder", nargs="?", default="../../Dataset")
    a.add_argument("--calib", default="../data/own/charuco_realme_v3.json")
    a.add_argument("--every", type=int, default=15)
    a.add_argument("--scale", type=float, default=0.5)
    a.add_argument("--limit", type=int, default=70)
    a.add_argument("--only", nargs="*", default=None,
                   help="run just these take names, for resuming")
    args = a.parse_args()
    main(args.folder, Path(args.calib), args.every, args.scale, args.limit,
         set(args.only) if args.only else None)
