"""Render stage-1 output as static PNGs: overlay strip, geometry panels, and time series.

Produces two files per clip:
  <clip>_strip.png    six frames across the clip with skeleton, TCP frame and grasp state
  <clip>_panels.png   depth map, TCP-frame cloud from two viewpoints, and the trajectory plots
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hand_backends import EDGES
from tcp import six_d_to_rot

BONE = (255, 205, 60)
JOINT = (70, 240, 255)


def draw_overlay(frame: np.ndarray, uv: np.ndarray, R: np.ndarray, p: np.ndarray,
                 K: np.ndarray, grasping: bool, label: str) -> np.ndarray:
    vis = frame.copy()
    hull = cv2.convexHull(uv.astype(np.int32))
    cv2.polylines(vis, [hull], True, (0, 0, 255), 2)          # pixels removed from the cloud
    for i, j in EDGES:
        cv2.line(vis, tuple(uv[i].astype(int)), tuple(uv[j].astype(int)), BONE, 2, cv2.LINE_AA)
    for q in uv:
        cv2.circle(vis, tuple(q.astype(int)), 3, JOINT, -1, cv2.LINE_AA)

    tcp_px = 0.5 * (uv[4] + uv[8])
    col = (60, 60, 255) if grasping else (80, 255, 120)
    cv2.circle(vis, tuple(tcp_px.astype(int)), 11, col, 3, cv2.LINE_AA)
    for vec, c in [(R[:, 0], (0, 0, 255)), (R[:, 1], (0, 255, 0)), (R[:, 2], (255, 90, 0))]:
        e = p + vec * 0.06
        if e[2] > 1e-6:
            u = K @ (e / e[2])
            cv2.arrowedLine(vis, tuple(tcp_px.astype(int)), (int(u[0]), int(u[1])), c, 2,
                            cv2.LINE_AA, tipLength=0.3)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 42), (20, 20, 20), -1)
    cv2.putText(vis, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def strip(npz: Path, video: Path, out: Path, n: int = 6) -> None:
    d = np.load(npz)
    uv, valid, grasp, ap, pos, rot6d, K = (d["uv"], d["valid"].astype(bool), d["grasp"],
                                           d["aperture"], d["tcp_pos"], d["tcp_rot6d"], d["K"])
    idx = np.flatnonzero(valid)
    if len(idx) == 0:
        print("no valid frames"); return
    picks = idx[np.linspace(0, len(idx) - 1, n).astype(int)]

    cap = cv2.VideoCapture(str(video))
    tiles = []
    for t in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
        ok, frame = cap.read()
        if not ok:
            continue
        lab = f"f{t:03d}  ap {ap[t]:.2f}  {'GRASP' if grasp[t] else 'open '}  z {pos[t][2]:.2f}m"
        vis = draw_overlay(frame, uv[t], six_d_to_rot(rot6d[t]), pos[t], K, bool(grasp[t]), lab)
        tiles.append(cv2.resize(vis, (640, 360)))
    cap.release()
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles) - len(tiles) % 3, 3)]
    cv2.imwrite(str(out), np.vstack(rows))
    print("wrote", out)


def panels(npz: Path, video: Path, out: Path, depth_model=None) -> None:
    d = np.load(npz)
    valid, grasp, ap, pos, cloud = (d["valid"].astype(bool), d["grasp"], d["aperture"],
                                    d["tcp_pos"], d["cloud"])
    idx = np.flatnonzero(valid)
    t_show = int(idx[len(idx) // 2]) if len(idx) else 0
    T = len(pos)

    fig = plt.figure(figsize=(16, 9), facecolor="white")
    gs = fig.add_gridspec(3, 3, hspace=0.42, wspace=0.28)

    # depth map for one frame, recomputed on demand (we do not cache depth to disk)
    ax = fig.add_subplot(gs[0, 0])
    cap = cv2.VideoCapture(str(video)); cap.set(cv2.CAP_PROP_POS_FRAMES, t_show)
    ok, frame = cap.read(); cap.release()
    if ok and depth_model is not None:
        dm = depth_model(frame)
        im = ax.imshow(dm, cmap="turbo")
        plt.colorbar(im, ax=ax, fraction=0.04, label="m")
        ax.set_title(f"metric depth, frame {t_show}", fontsize=10)
    elif ok:
        ax.imshow(frame[:, :, ::-1]); ax.set_title(f"frame {t_show}", fontsize=10)
    ax.axis("off")

    # TCP-frame cloud, two orthogonal views. This is literally the policy's observation.
    pts = cloud[t_show]
    pts = pts[np.abs(pts).sum(-1) > 0]
    for k, (a, b, names) in enumerate([(0, 1, "x-y (looking down the approach axis)"),
                                       (0, 2, "x-z (side)")]):
        axc = fig.add_subplot(gs[0, 1 + k])
        if len(pts):
            sc = axc.scatter(pts[:, a] * 100, pts[:, b] * 100, c=pts[:, 2] * 100, s=2, cmap="viridis")
            plt.colorbar(sc, ax=axc, fraction=0.04, label="z (cm)")
        axc.plot(0, 0, "r+", ms=14, mew=2)
        axc.set_title(f"TCP-frame cloud {names}\n{len(pts)} pts", fontsize=9)
        axc.set_xlabel("cm"); axc.set_aspect("equal"); axc.grid(alpha=0.25)

    def shade_grasp(axx):
        on = None
        for t in range(T):
            if grasp[t] and on is None:
                on = t
            elif not grasp[t] and on is not None:
                axx.axvspan(on, t, color="tab:red", alpha=0.15, lw=0); on = None
        if on is not None:
            axx.axvspan(on, T, color="tab:red", alpha=0.15, lw=0)

    ax1 = fig.add_subplot(gs[1, :])
    ax1.plot(np.where(valid, ap, np.nan), lw=1.6, color="tab:blue", label="aperture (scale-free)")
    ax1.axhline(0.35, ls="--", c="k", lw=0.8, label="grasp threshold")
    shade_grasp(ax1)
    ax1.fill_between(range(T), 0, 1, where=~valid, color="0.85", lw=0, label="hand not tracked")
    ax1.set_ylim(-0.02, 1.05); ax1.set_ylabel("aperture"); ax1.legend(fontsize=8, ncol=4, loc="lower left")
    ax1.set_title("grip opening and detected contact intervals", fontsize=10)

    ax2 = fig.add_subplot(gs[2, 0:2])
    for k, (lab, c) in enumerate([("x", "tab:red"), ("y", "tab:green"), ("z", "tab:blue")]):
        ax2.plot(np.where(valid, pos[:, k], np.nan), color=c, lw=1.4, label=f"TCP {lab}")
    shade_grasp(ax2)
    ax2.set_xlabel("frame"); ax2.set_ylabel("m"); ax2.legend(fontsize=8, ncol=3)
    ax2.set_title("virtual TCP trajectory, camera frame", fontsize=10)

    ax3 = fig.add_subplot(gs[2, 2])
    step = np.full(T, np.nan)
    iv = np.flatnonzero(valid)
    for a, b in zip(iv[:-1], iv[1:]):
        step[b] = np.linalg.norm(pos[b] - pos[a]) * 1e3
    ax3.plot(step, lw=1.2, color="tab:purple")
    ax3.axhline(50, ls="--", c="k", lw=0.8)
    ax3.set_title("per-frame TCP step (mm)\ndashed = 1.5 m/s reject limit", fontsize=9)
    ax3.set_xlabel("frame")

    fig.suptitle(f"{npz.parent.name}  |  {int(valid.sum())}/{T} frames tracked  |  "
                 f"depth scale x{float(d['scale']):.2f}", fontsize=12)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("npz"); a.add_argument("video")
    a.add_argument("--outdir", default=None)
    a.add_argument("--no-depth", action="store_true")
    args = a.parse_args()

    npz, video = Path(args.npz), Path(args.video)
    outdir = Path(args.outdir or npz.parent); outdir.mkdir(parents=True, exist_ok=True)
    name = npz.parent.name
    dm = None
    if not args.no_depth:
        import depth_backends as dep
        dm = dep.DepthAnythingV2Metric()
    strip(npz, video, outdir / f"{name}_strip.png")
    panels(npz, video, outdir / f"{name}_panels.png", dm)
