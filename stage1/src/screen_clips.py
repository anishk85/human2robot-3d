"""Rank candidate clips by how usable they are, before spending depth compute on them.

Hand tracking alone is cheap (CPU), so screen first: a clip is only worth the full pipeline
if the hand is visible for a decent stretch, the grip visibly opens and closes, and the hand
is large enough in frame for landmarks to mean anything.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import hand_backends as hb
from tcp import aperture


def screen(path: Path, hand, stride: int = 2, width: int = 640) -> dict:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    oks, aps, areas = [], [], []
    t = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if t % stride == 0:
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (width, int(h * width / w)))
            hf = hand(small, int(t / fps * 1000))
            oks.append(hf.ok)
            if hf.ok:
                aps.append(aperture(hf.xyz_local, 0.015, 0.095))
                hull = cv2.convexHull(hf.uv.astype(np.float32))
                areas.append(cv2.contourArea(hull) / (small.shape[0] * small.shape[1]))
        t += 1
    cap.release()

    oks = np.array(oks, bool)
    runs, cur = [], 0
    for x in oks:
        cur = cur + 1 if x else 0
        runs.append(cur)
    aps = np.array(aps) if aps else np.array([1.0])
    rate = float(oks.mean()) if len(oks) else 0.0
    ap_span = float(aps.max() - aps.min())
    longest = int(max(runs) * stride) if runs else 0
    area = float(np.median(areas)) if areas else 0.0
    # usable = hand present, grip varies, hand big enough to trust, held for over a second
    score = rate * min(ap_span / 0.5, 1.0) * min(area / 0.05, 1.0) * min(longest / (fps * 1.5), 1.0)
    return dict(clip=path.name, frames=t, rate=rate, ap_span=ap_span,
                longest_run_frames=longest, hand_area_frac=area, score=float(score))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("videos", nargs="+")
    a.add_argument("--out", default="../data/out/screen.json")
    args = a.parse_args()

    hand = hb.MediaPipeHand(min_conf=0.3, mode="video")
    rows = []
    for p in args.videos:
        r = screen(Path(p), hand)
        rows.append(r)
        print(f"{r['clip']:34s} rate {r['rate']*100:5.1f}%  grip span {r['ap_span']:.2f}  "
              f"run {r['longest_run_frames']:3d}f  area {r['hand_area_frac']*100:4.1f}%  score {r['score']:.3f}")
    rows.sort(key=lambda x: -x["score"])
    Path(args.out).write_text(json.dumps(rows, indent=2))
    print("\nbest clips:")
    for r in rows[:5]:
        print(f"  {r['score']:.3f}  {r['clip']}")
