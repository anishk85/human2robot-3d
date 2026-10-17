"""Side-by-side comparison of two hand backends on the same frames.

Left column is one backend, right the other, on frames both marked valid, so the landmark
quality difference is visible rather than argued.

    python viz_compare.py <clipA.npz> <clipB.npz> <video.mp4> --labels mediapipe wilor_det
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from viz_zoom import crop_hand, draw_hand


def main(npz_a: Path, npz_b: Path, video: Path, out: Path, labels: tuple[str, str],
         n: int = 4, size: int = 460) -> None:
    A, B = np.load(npz_a), np.load(npz_b)
    va, vb = A["valid"].astype(bool), B["valid"].astype(bool)
    T = min(len(va), len(vb))
    both = np.flatnonzero(va[:T] & vb[:T])
    if len(both) < n:
        print(f"only {len(both)} frames valid in both"); 
        if len(both) == 0:
            return
        n = len(both)
    picks = both[np.linspace(0, len(both) - 1, n).astype(int)]

    cap = cv2.VideoCapture(str(video))
    rows = []
    for t in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
        ok, frame = cap.read()
        if not ok:
            continue
        tiles = []
        for d, lab in ((A, labels[0]), (B, labels[1])):
            patch, uvp, _ = crop_hand(frame, d["uv"][t], size)
            vis = draw_hand(patch, uvp, show_ids=False)
            cl = float(d["closure"][t]) if "closure" in d.files else float("nan")
            bar = np.full((40, vis.shape[1], 3), 24, np.uint8)
            cv2.putText(bar, f"{lab}  f{t}  ap {d['aperture'][t]:.2f}  cl {cl:.2f}"
                             f"{'  GRASP' if d['grasp'][t] else ''}",
                        (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                        (120, 160, 255) if d["grasp"][t] else (220, 220, 220), 1, cv2.LINE_AA)
            tiles.append(np.vstack([bar, vis]))
        rows.append(np.hstack(tiles))
    cap.release()
    if not rows:
        print("nothing rendered"); return
    grid = np.vstack(rows)
    head = np.full((42, grid.shape[1], 3), 24, np.uint8)
    cv2.putText(head, f"same frames, same downstream pipeline: {labels[0]} (left) vs {labels[1]} (right)",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.imwrite(str(out), np.vstack([head, grid]))
    print("wrote", out, f"({grid.shape[1]}x{grid.shape[0]})")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("npz_a"); a.add_argument("npz_b"); a.add_argument("video")
    a.add_argument("--labels", nargs=2, default=["A", "B"])
    a.add_argument("--n", type=int, default=4)
    a.add_argument("--out", required=True)
    args = a.parse_args()
    main(Path(args.npz_a), Path(args.npz_b), Path(args.video), Path(args.out),
         tuple(args.labels), args.n)
