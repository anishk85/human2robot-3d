"""Split a clip into shots and keep only segments where the camera is (nearly) static.

We estimate camera motion from sparse optical flow in a border band of the image, which is
mostly background. A hand moving in the centre therefore does not count as camera motion.
This replaces the SLAM stage that dynamic-camera methods (Dyn-HaMR) need, and matches our
real setup, where the camera is bolted down.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def border_mask(h: int, w: int, frac: float) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    bh, bw = int(h * frac), int(w * frac)
    m[:bh], m[-bh:], m[:, :bw], m[:, -bw:] = 255, 255, 255, 255
    return m


def motion_profile(path: Path, border_frac: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Return per-frame (background flow magnitude, frame-difference score, fps)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    prev_gray, mask = None, None
    flow_mag, shot_score = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_gray is None:
            mask = border_mask(*gray.shape[:2], border_frac)
            flow_mag.append(0.0)
            shot_score.append(0.0)
        else:
            pts = cv2.goodFeaturesToTrack(prev_gray, 300, 0.01, 8, mask=mask)
            if pts is None or len(pts) < 20:
                flow_mag.append(np.nan)
            else:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None)
                good = st.ravel() == 1
                d = np.linalg.norm(nxt[good] - pts[good], axis=-1).ravel() if good.any() else np.array([np.nan])
                flow_mag.append(float(np.median(d)))
            shot_score.append(float(np.mean(cv2.absdiff(prev_gray, gray)) / 255.0))
        prev_gray = gray
    cap.release()
    return np.array(flow_mag), np.array(shot_score), fps


def static_segments(flow: np.ndarray, shots: np.ndarray, fps: float,
                    flow_thresh: float, min_sec: float) -> list[tuple[int, int]]:
    cut = shots > 0.22                                  # hard scene change
    ok = (np.nan_to_num(flow, nan=1e9) < flow_thresh) & ~cut
    segs, start = [], None
    for i, good in enumerate(ok):
        if good and start is None:
            start = i
        elif not good and start is not None:
            segs.append((start, i))
            start = None
    if start is not None:
        segs.append((start, len(ok)))
    return [(s, e) for s, e in segs if (e - s) / fps >= min_sec]


def cut_segments(path: Path, segs: list[tuple[int, int]], fps: float, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for k, (s, e) in enumerate(segs):
        dst = out_dir / f"{path.stem}_seg{k:02d}.mp4"
        import subprocess
        subprocess.run(["ffmpeg", "-y", "-i", str(path), "-ss", f"{s / fps:.3f}",
                        "-t", f"{(e - s) / fps:.3f}", "-an", "-c:v", "libx264",
                        "-crf", "18", str(dst)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        written.append(dst)
    return written


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default="../data/clips/static")
    ap.add_argument("--flow-thresh", type=float, default=1.2)
    ap.add_argument("--min-sec", type=float, default=2.0)
    ap.add_argument("--border-frac", type=float, default=0.18)
    a = ap.parse_args()

    p = Path(a.video)
    flow, shots, fps = motion_profile(p, a.border_frac)
    segs = static_segments(flow, shots, fps, a.flow_thresh, a.min_sec)
    print(f"{len(flow)} frames @ {fps:.1f} fps | median bg flow {np.nanmedian(flow):.2f} px")
    print(f"{len(segs)} static segments: {[(round(s/fps,1), round(e/fps,1)) for s, e in segs]}")
    paths = cut_segments(p, segs, fps, Path(a.out))
    (Path(a.out) / f"{p.stem}_segments.json").write_text(
        json.dumps({"fps": fps, "segments": segs, "files": [str(x) for x in paths]}, indent=2))
    for x in paths:
        print(" ->", x)
