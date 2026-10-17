"""
Demo overlay: annotate the demonstration and hide the room around it.

Two passes. The first finds where the action happens across the WHOLE clip --
every hand keypoint and every marker corner -- and builds one static region
from it. The second renders with that fixed region. A per-frame region tracks
the hands and turns into a moving spotlight that hides the table itself; the
work surface does not move, so the mask should not either.

Both hands are drawn. The project's own detector wrapper returns a single best
hand, chosen for trajectory continuity, which is right for retargeting and
wrong here: these takes are two-handed and it silently dropped whichever hand
it was not following. This talks to the underlying YOLO directly and keeps
every detection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ARUCO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
         (0, 17), (17, 18), (18, 19), (19, 20)]
SCENE_IDS, OBJ_IDS = {0, 1}, set(range(10, 16))
HAND_C = {"right": (60, 220, 60), "left": (235, 200, 90)}


def frames_of(video, start, every, n, scale):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
    i = kept = 0
    while kept < n:
        ok, img = cap.read()
        if not ok:
            break
        if i % every == 0:
            yield kept, start + kept * every / fps, cv2.resize(img, None, fx=scale, fy=scale)
            kept += 1
        i += 1
    cap.release()


def detect_hands(yolo, img, conf=0.25):
    """Every hand in the frame: (label, 21x2 keypoints)."""
    res = yolo(img, verbose=False, conf=conf, imgsz=640)[0]
    if res.keypoints is None or len(res.boxes) == 0:
        return []
    out = []
    for i, box in enumerate(res.boxes):
        uv = res.keypoints.xy[i].cpu().numpy().astype(np.float32)
        if uv.shape != (21, 2):
            continue
        lab = str(res.names.get(int(box.cls), "")).lower() or "right"
        out.append((lab, uv))
    return out


def detect_tags(img, K, dist):
    det = cv2.aruco.ArucoDetector(ARUCO, cv2.aruco.DetectorParameters())
    cs, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    out = []
    if ids is None:
        return out
    for c, ii in zip(cs, ids.flatten()):
        ii = int(ii)
        if ii not in SCENE_IDS | OBJ_IDS:
            continue
        mm = 150.0 if ii in SCENE_IDS else 40.0
        q = c.reshape(4, 2).astype(np.float32)
        h = mm / 2000.0
        obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)
        ok, rv, tv = cv2.solvePnP(obj, q, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            out.append((ii, q, cv2.Rodrigues(rv)[0], tv.ravel(), mm))
    return out


def draw_axes(img, R, t, K, dist, length):
    pts, _ = cv2.projectPoints(
        np.float32([[0, 0, 0], [length, 0, 0], [0, length, 0], [0, 0, length]]),
        cv2.Rodrigues(R)[0], t.reshape(3, 1), K, dist)
    p = pts.reshape(-1, 2).astype(int)
    for q, c in zip(p[1:], ((0, 0, 255), (0, 255, 0), (255, 0, 0))):
        cv2.line(img, tuple(p[0]), tuple(q), c, 3, cv2.LINE_AA)


def static_region(shape, pts, pad=0.14, feather=0.02):
    """One mask for the clip: the hull of everything that ever mattered, grown."""
    h, w = shape[:2]
    m = np.zeros((h, w), np.float32)
    if len(pts) < 3:
        m[int(0.08 * h):int(0.97 * h), int(0.04 * w):int(0.96 * w)] = 1.0
    else:
        cv2.fillConvexPoly(m, cv2.convexHull(np.array(pts, np.float32)).astype(np.int32), 1.0)
        k = int(max(h, w) * pad) | 1
        m = cv2.dilate(m, np.ones((k, k), np.uint8))
    k = int(max(h, w) * feather) | 1
    return cv2.GaussianBlur(m, (k, k), 0)


def hide_outside(img, m, dark=(16, 16, 16)):
    a = m[:, :, None]
    fill = np.empty_like(img, np.float32)
    fill[:] = dark
    return np.clip(img.astype(np.float32) * a + fill * (1 - a), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--calib", default="../data/own/calib_landscape_flat.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=140)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--dark", type=int, nargs=3, default=[16, 16, 16])
    ap.add_argument("--pad", type=float, default=0.14)
    a = ap.parse_args()

    K = np.array(json.loads(Path(a.calib).read_text())["K"], float) * a.scale
    K[2, 2] = 1.0
    dist = np.zeros(5)

    from ultralytics import YOLO
    yolo = YOLO("../models/wilor_detector.pt")

    # ---- pass 1: where does anything happen -------------------------------
    pts, cache = [], []
    for k, t, img in frames_of(a.video, a.start, a.every, a.n, a.scale):
        hs = detect_hands(yolo, img)
        tg = detect_tags(img, K, dist)
        for _, uv in hs:
            pts.extend(uv.tolist())
        for _, q, _, _, _ in tg:
            pts.extend(q.tolist())
        cache.append((t, hs, tg))
        shape = img.shape
    print(f"pass 1: {len(cache)} frames, {len(pts)} anchor points", flush=True)
    m = static_region(shape, pts, a.pad)
    print(f"keep region: {100*(m > 0.5).mean():.0f}% of the frame", flush=True)

    # ---- pass 2: render ----------------------------------------------------
    frames, nhand = [], 0
    for (k, t, img), (_, hs, tg) in zip(
            frames_of(a.video, a.start, a.every, a.n, a.scale), cache):
        vis = hide_outside(img, m, tuple(a.dark))
        for ii, q, R, tv, mm in tg:
            col = (0, 220, 255) if ii in SCENE_IDS else (255, 180, 60)
            cv2.polylines(vis, [q.astype(int)], True, col, 2, cv2.LINE_AA)
            cv2.putText(vis, f"id{ii}", tuple(q.astype(int)[0] + [0, -8]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
            draw_axes(vis, R, tv, K, dist, mm / 2000.0)
        for lab, uv in hs:
            c = HAND_C.get(lab, HAND_C["right"])
            for x, y in BONES:
                cv2.line(vis, tuple(uv[x].astype(int)), tuple(uv[y].astype(int)),
                         c, 2, cv2.LINE_AA)
            for u, v in uv.astype(int):
                cv2.circle(vis, (u, v), 4, (255, 255, 255), -1, cv2.LINE_AA)
        nhand += bool(hs)

        sides = "+".join(sorted({l for l, _ in hs})) if hs else "none"
        tags = sorted({i for i, *_ in tg})
        lbl = f"t={t:5.1f}s   hands={sides}   tags={tags if tags else 'none'}"
        bar = np.full((40, vis.shape[1], 3), 18, np.uint8)
        cv2.putText(bar, lbl, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (240, 240, 240), 1, cv2.LINE_AA)
        frames.append(np.vstack([bar, vis]))

    import imageio.v2 as iio
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fps = (cv2.VideoCapture(a.video).get(cv2.CAP_PROP_FPS) or 30.0) / a.every
    iio.mimsave(a.out, [f[:, :, ::-1] for f in frames], fps=fps, quality=9)
    print(f"wrote {a.out}: {len(frames)} frames, hands on {nhand} "
          f"({100*nhand/max(len(frames),1):.0f}%)")


if __name__ == "__main__":
    main()
