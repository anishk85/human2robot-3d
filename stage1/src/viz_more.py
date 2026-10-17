"""Further diagnostic figures for a stage-1 npz.

  <clip>_traj.png     TCP path in three orthogonal projections, grasp phase marked
  <clip>_cloudseq.png the policy observation evolving through reach, grasp and transport
  <clip>_signals.png  why pinch aperture alone misses a power grasp
  <clip>_scale.png    depth and scale diagnostics for the monocular scale problem
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _grasp_spans(grasp: np.ndarray) -> list[tuple[int, int]]:
    spans, on = [], None
    for t, g in enumerate(grasp):
        if g and on is None:
            on = t
        elif not g and on is not None:
            spans.append((on, t)); on = None
    if on is not None:
        spans.append((on, len(grasp)))
    return spans


def trajectory(d, out: Path) -> None:
    pos, grasp, valid = d["tcp_pos"], d["grasp"], d["valid"].astype(bool)
    p = pos[valid]
    g = grasp[valid]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), facecolor="white")
    views = [(0, 1, "x", "y", "top view"), (0, 2, "x", "z", "side view"), (1, 2, "y", "z", "front view")]
    for ax, (a, b, la, lb, title) in zip(axes, views):
        ax.plot(p[:, a] * 100, p[:, b] * 100, "-", color="0.75", lw=1.2, zorder=1)
        sc = ax.scatter(p[:, a] * 100, p[:, b] * 100, c=np.arange(len(p)), cmap="viridis",
                        s=14, zorder=2)
        if g.any():
            ax.scatter(p[g, a] * 100, p[g, b] * 100, facecolors="none", edgecolors="tab:red",
                       s=70, lw=1.4, zorder=3, label="grasp")
            ax.legend(fontsize=8)
        ax.plot(p[0, a] * 100, p[0, b] * 100, "ks", ms=8, zorder=4)
        ax.plot(p[-1, a] * 100, p[-1, b] * 100, "k^", ms=8, zorder=4)
        ax.set_xlabel(f"{la} (cm)"); ax.set_ylabel(f"{lb} (cm)")
        ax.set_title(title, fontsize=10); ax.grid(alpha=0.25); ax.set_aspect("equal")
    plt.colorbar(sc, ax=axes[-1], fraction=0.045, label="frame order")
    fig.suptitle("virtual TCP path (square = start, triangle = end, red ring = grasp)", fontsize=12)
    fig.tight_layout(); fig.savefig(out, dpi=110, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


def cloud_sequence(d, out: Path, n: int = 6) -> None:
    cloud, valid, grasp, ap = d["cloud"], d["valid"].astype(bool), d["grasp"], d["aperture"]
    idx = np.flatnonzero(valid)
    if len(idx) < n:
        print("too few valid frames for a cloud sequence"); return
    # spread the samples over the clip, but make sure the grasp phase is represented: a
    # sequence of six "open" frames says nothing about what the observation looks like during
    # contact, which is the part that matters
    grasp_idx = idx[grasp[idx]]
    if len(grasp_idx) >= 2:
        n_g = min(n // 2, len(grasp_idx))
        picks = np.concatenate([
            idx[np.linspace(0, len(idx) - 1, n - n_g).astype(int)],
            grasp_idx[np.linspace(0, len(grasp_idx) - 1, n_g).astype(int)],
        ])
        picks = np.unique(picks)[:n]
    else:
        picks = idx[np.linspace(0, len(idx) - 1, n).astype(int)]

    fig, axes = plt.subplots(2, n, figsize=(2.7 * n, 6), facecolor="white")
    for k, t in enumerate(picks):
        pts = cloud[t]
        pts = pts[np.abs(pts).sum(-1) > 0]
        for row, (a, b, lab) in enumerate([(0, 1, "x-y"), (0, 2, "x-z")]):
            ax = axes[row, k]
            if len(pts):
                ax.scatter(pts[:, a] * 100, pts[:, b] * 100, c=pts[:, 2] * 100, s=1.6,
                           cmap="viridis")
            ax.plot(0, 0, "r+", ms=11, mew=2)
            ax.set_xlim(-18, 18); ax.set_ylim(-18, 18)
            ax.set_aspect("equal"); ax.grid(alpha=0.2)
            ax.set_xticklabels([]); ax.set_yticklabels([])
            if row == 0:
                ax.set_title(f"f{t}  ap {ap[t]:.2f}\n{'GRASP' if grasp[t] else 'open'}",
                             fontsize=9, color="tab:red" if grasp[t] else "black")
            if k == 0:
                ax.set_ylabel(lab, fontsize=10)
    fig.suptitle("the policy observation over time: TCP-frame cloud, hand points removed "
                 "(red cross = gripper origin, axes in cm)", fontsize=12)
    fig.tight_layout(); fig.savefig(out, dpi=110, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


def signals(d, out: Path) -> None:
    ap, valid, grasp = d["aperture"], d["valid"].astype(bool), d["grasp"]
    cl = d["closure"] if "closure" in d.files else None
    T = len(ap)
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.4), sharex=True, facecolor="white")

    ax = axes[0]
    ax.plot(np.where(valid, ap, np.nan), lw=1.8, color="tab:blue", label="pinch aperture (1 = open)")
    ax.axhline(0.35, ls="--", c="tab:blue", lw=0.9, label="a fixed pinch threshold")
    ax.set_ylim(-0.02, 1.05); ax.set_ylabel("aperture")
    ax.set_title("pinch aperture never crosses its threshold on this clip: the hand wraps a "
                 "handle, so the thumb and index tips stay apart throughout the grasp", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[1]
    if cl is not None:
        ax.plot(np.where(valid, cl, np.nan), lw=1.8, color="tab:orange",
                label="closure = max(pinch, finger curl)")
        c = cl[valid]
        if c.size:
            lo, hi = np.quantile(c, 0.10), np.quantile(c, 0.95)
            if hi - lo >= 0.12:
                ax.axhline(lo + 0.75 * (hi - lo), ls="--", c="tab:red", lw=1.0,
                           label="enter (from this clip's range)")
                ax.axhline(lo + 0.55 * (hi - lo), ls=":", c="tab:red", lw=1.0, label="exit")
    ax.set_ylabel("closure"); ax.set_xlabel("frame")
    ax.set_title("closure with per-clip hysteresis thresholds does detect the grasp", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")

    for ax in axes:
        for a, b in _grasp_spans(grasp):
            ax.axvspan(a, b, color="tab:red", alpha=0.15, lw=0)
        ax.fill_between(range(T), *ax.get_ylim(), where=~valid, color="0.88", lw=0)
        ax.grid(alpha=0.2)
    fig.tight_layout(); fig.savefig(out, dpi=110, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


def scale_diag(d, out: Path) -> None:
    cloud, valid, pos = d["cloud"], d["valid"].astype(bool), d["tcp_pos"]
    scale = float(d["scale"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), facecolor="white")

    ax = axes[0]
    z = pos[valid][:, 2]
    ax.hist(z, bins=24, color="tab:blue", alpha=0.85)
    ax.axvline(np.median(z), c="k", ls="--", lw=1, label=f"median {np.median(z):.2f} m")
    ax.set_xlabel("TCP depth (m)"); ax.set_ylabel("frames")
    ax.set_title(f"TCP working depth\napplied scale x{scale:.2f}", fontsize=10)
    ax.legend(fontsize=8)

    ax = axes[1]
    spread = [np.linalg.norm(cloud[t][np.abs(cloud[t]).sum(-1) > 0], axis=1).max() * 100
              for t in np.flatnonzero(valid) if (np.abs(cloud[t]).sum(-1) > 0).any()]
    ax.hist(spread, bins=20, color="tab:green", alpha=0.85)
    ax.set_xlabel("ROI radius actually used (cm)"); ax.set_ylabel("frames")
    ax.set_title("adaptive ROI: how far the crop had to\nreach to find enough geometry", fontsize=10)

    ax = axes[2]
    iv = np.flatnonzero(valid)
    speed = np.array([np.linalg.norm(pos[b] - pos[a]) / (b - a) * 30 for a, b in zip(iv[:-1], iv[1:])])
    ax.hist(speed, bins=24, color="tab:purple", alpha=0.85)
    ax.axvline(1.5, c="k", ls="--", lw=1, label="1.5 m/s reject limit")
    ax.set_xlabel("implied hand speed (m/s)"); ax.set_ylabel("steps")
    ax.set_title("hand speed distribution\n(surviving frames)", fontsize=10)
    ax.legend(fontsize=8)

    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(out, dpi=110, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("npz"); a.add_argument("--outdir", default=None)
    args = a.parse_args()
    npz = Path(args.npz)
    outdir = Path(args.outdir or npz.parent); outdir.mkdir(parents=True, exist_ok=True)
    name = npz.parent.name
    d = np.load(npz)
    trajectory(d, outdir / f"{name}_traj.png")
    cloud_sequence(d, outdir / f"{name}_cloudseq.png")
    signals(d, outdir / f"{name}_signals.png")
    scale_diag(d, outdir / f"{name}_scale.png")
