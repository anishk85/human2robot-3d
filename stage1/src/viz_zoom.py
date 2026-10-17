"""Close-up inspection of the drawn hand pose, for judging landmark quality by eye.

The whole-frame overlays are too small to tell a good fingertip from a plausible-looking wrong
one. This crops tightly to the hand, upscales, and draws each finger in its own colour with
joint indices, so mis-assigned fingers and drifting tips are visible.

    python viz_zoom.py ../data/out/<clip>/stage1.npz ../data/raw/<clip>.mp4
    python viz_zoom.py ... --phase grasp      # only frames during contact
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from hand_backends import INDEX_MCP, INDEX_TIP, PINKY_MCP, THUMB_TIP
from tcp import closure_signal, finger_curl, scale_free_aperture, six_d_to_rot

# one colour per finger so a swapped assignment is obvious at a glance
# BGR tuples, with the name of the colour as it actually appears
CHAINS = {
    "thumb":  ([0, 1, 2, 3, 4], (90, 90, 255)),        # red
    "index":  ([0, 5, 6, 7, 8], (70, 230, 255)),       # yellow
    "middle": ([0, 9, 10, 11, 12], (120, 255, 120)),   # green
    "ring":   ([0, 13, 14, 15, 16], (255, 190, 90)),   # cyan
    "pinky":  ([0, 17, 18, 19, 20], (255, 120, 220)),  # magenta
}


def crop_hand(frame: np.ndarray, uv: np.ndarray, size: int = 520,
              expand: float = 1.9) -> tuple[np.ndarray, np.ndarray, float]:
    h, w = frame.shape[:2]
    c = uv.mean(0)
    half = max((uv.max(0) - uv.min(0)).max(), 60.0) * expand / 2
    x0, y0 = int(max(0, c[0] - half)), int(max(0, c[1] - half))
    x1, y1 = int(min(w, c[0] + half)), int(min(h, c[1] + half))
    patch = frame[y0:y1, x0:x1]
    if patch.size == 0:
        return np.zeros((size, size, 3), np.uint8), uv, 1.0
    s = size / max(patch.shape[:2])
    patch = cv2.resize(patch, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    # letterbox to an exact square so tiles from different crops stack without a size mismatch
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[:patch.shape[0], :patch.shape[1]] = patch[:size, :size]
    return canvas, (uv - np.array([x0, y0])) * s, s


def draw_hand(patch: np.ndarray, uv: np.ndarray, show_ids: bool = True) -> np.ndarray:
    vis = patch.copy()
    for name, (chain, col) in CHAINS.items():
        for a, b in zip(chain[:-1], chain[1:]):
            cv2.line(vis, tuple(uv[a].astype(int)), tuple(uv[b].astype(int)), col, 3, cv2.LINE_AA)
    for i, q in enumerate(uv):
        p = tuple(q.astype(int))
        cv2.circle(vis, p, 6, (25, 25, 25), -1, cv2.LINE_AA)
        cv2.circle(vis, p, 4, (255, 255, 255), -1, cv2.LINE_AA)
        if show_ids:
            cv2.putText(vis, str(i), (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (255, 255, 0), 1, cv2.LINE_AA)
    # the two landmarks the virtual TCP is built from, and the TCP itself
    for j in (THUMB_TIP, INDEX_TIP):
        cv2.circle(vis, tuple(uv[j].astype(int)), 11, (0, 140, 255), 2, cv2.LINE_AA)
    tcp = 0.5 * (uv[THUMB_TIP] + uv[INDEX_TIP])
    cv2.drawMarker(vis, tuple(tcp.astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 26, 3, cv2.LINE_AA)
    # palm width, the denominator of the scale-free aperture
    cv2.line(vis, tuple(uv[INDEX_MCP].astype(int)), tuple(uv[PINKY_MCP].astype(int)),
             (200, 200, 200), 1, cv2.LINE_AA)
    return vis


def main(npz: Path, video: Path, out: Path, phase: str, n: int, size: int,
         show_ids: bool) -> None:
    d = np.load(npz)
    uv, valid, grasp = d["uv"], d["valid"].astype(bool), d["grasp"]
    ap, pos, rot6d = d["aperture"], d["tcp_pos"], d["tcp_rot6d"]
    closure = d["closure"] if "closure" in d.files else None

    pool = np.flatnonzero(valid & grasp) if phase == "grasp" else np.flatnonzero(valid)
    if len(pool) == 0:
        print(f"no frames for phase '{phase}'"); return
    picks = pool[np.linspace(0, len(pool) - 1, min(n, len(pool))).astype(int)]

    cap = cv2.VideoCapture(str(video))
    tiles = []
    for t in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
        ok, frame = cap.read()
        if not ok:
            continue
        patch, uvp, _ = crop_hand(frame, uv[t], size)
        vis = draw_hand(patch, uvp, show_ids)

        # project the TCP frame axes so orientation can be judged too
        R = six_d_to_rot(rot6d[t])
        tcp_px = 0.5 * (uvp[THUMB_TIP] + uvp[INDEX_TIP])
        for vec, col in [(R[:, 0], (60, 60, 255)), (R[:, 1], (60, 255, 60)), (R[:, 2], (255, 140, 0))]:
            tip = tcp_px + vec[:2] * 70
            cv2.arrowedLine(vis, tuple(tcp_px.astype(int)), tuple(tip.astype(int)), col, 2,
                            cv2.LINE_AA, tipLength=0.25)

        cl = float(closure[t]) if closure is not None else float("nan")
        bar = np.full((62, vis.shape[1], 3), 24, np.uint8)
        cv2.putText(bar, f"f{t}  ap {ap[t]:.2f}  closure {cl:.2f}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, f"{'GRASP' if grasp[t] else 'open'}   z {pos[t][2]:.2f} m", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (90, 90, 255) if grasp[t] else (150, 255, 150), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, vis]))
    cap.release()

    if not tiles:
        print("no frames rendered"); return
    cols = 3 if len(tiles) >= 3 else len(tiles)
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles) - len(tiles) % cols, cols)]
    grid = np.vstack(rows) if rows else tiles[0]
    legend = np.full((44, grid.shape[1], 3), 24, np.uint8)
    cv2.putText(legend, "thumb=red index=yellow middle=green ring=cyan pinky=magenta | "
                        "orange rings = TCP landmarks (4,8), red cross = virtual TCP, grey = palm width",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.imwrite(str(out), np.vstack([legend, grid]))
    print("wrote", out, f"({grid.shape[1]}x{grid.shape[0]})")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("npz"); a.add_argument("video")
    a.add_argument("--phase", default="all", choices=["all", "grasp"])
    a.add_argument("--n", type=int, default=6)
    a.add_argument("--size", type=int, default=520)
    a.add_argument("--no-ids", action="store_true")
    a.add_argument("--out", default=None)
    args = a.parse_args()
    npz = Path(args.npz)
    out = Path(args.out) if args.out else npz.parent / f"{npz.parent.name}_zoom_{args.phase}.png"
    main(npz, Path(args.video), out, args.phase, args.n, args.size, not args.no_ids)
