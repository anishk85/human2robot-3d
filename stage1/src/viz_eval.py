"""Visualise the HO-3D ground-truth evaluation: predictions against truth, and error structure.

    python viz_eval.py --seq ../data/ho3d/train/ABF12 --n 60
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import depth_backends as dep
import hand_backends as hb
from eval_ho3d import load_gt, procrustes_align, project
from hand_backends import EDGES

JOINT_NAMES = ["wrist", "thm1", "thm2", "thm3", "THMtip", "idx1", "idx2", "idx3", "IDXtip",
               "mid1", "mid2", "mid3", "MIDtip", "rng1", "rng2", "rng3", "RNGtip",
               "pky1", "pky2", "pky3", "PKYtip"]


def overlay_panel(seq: Path, out: Path, n_tiles: int = 6, stride: int = 17) -> list[dict]:
    hand = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer="right")
    metas = sorted((seq / "meta").glob("*.pkl"))
    rgbs = {p.stem: p for p in (seq / "rgb").glob("*.jpg")}
    pairs = [(m, rgbs[m.stem]) for m in metas if m.stem in rgbs][::stride]

    tiles, rows = [], []
    for meta_p, rgb_p in pairs:
        if len(tiles) >= n_tiles:
            break
        gt = load_gt(meta_p)
        img = cv2.imread(str(rgb_p))
        if not gt or img is None:
            continue
        hf = hand(img)
        if not hf.ok:
            continue
        gt_uv = project(gt["joints"], gt["K"])
        err = np.linalg.norm(hf.uv - gt_uv, axis=1)
        rows.append(dict(frame=meta_p.stem, err=err, gt_uv=gt_uv, pred_uv=hf.uv,
                         kconf=hf.kconf, gt3d=gt["joints"] * np.array([1.0, -1.0, -1.0])))

        vis = cv2.resize(img, (img.shape[1] * 2, img.shape[0] * 2))
        s = 2.0
        for i, j in EDGES:                                   # ground truth in green
            cv2.line(vis, tuple((gt_uv[i] * s).astype(int)), tuple((gt_uv[j] * s).astype(int)),
                     (90, 230, 90), 2, cv2.LINE_AA)
        for i, j in EDGES:                                   # prediction in orange
            cv2.line(vis, tuple((hf.uv[i] * s).astype(int)), tuple((hf.uv[j] * s).astype(int)),
                     (40, 160, 255), 2, cv2.LINE_AA)
        for k in range(21):                                  # error as a connecting segment
            cv2.line(vis, tuple((gt_uv[k] * s).astype(int)), tuple((hf.uv[k] * s).astype(int)),
                     (240, 80, 240), 1, cv2.LINE_AA)
        bar = np.full((46, vis.shape[1], 3), 24, np.uint8)
        cv2.putText(bar, f"f{meta_p.stem}  2D err mean {err.mean():.1f} px  max {err.max():.1f} px",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, vis]))

    if tiles:
        grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles) - len(tiles) % 3, 3)])
        head = np.full((46, grid.shape[1], 3), 24, np.uint8)
        cv2.putText(head, "HO-3D: ground truth (green) vs WiLoR detector (orange), "
                          "magenta segments show the per-joint error",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.imwrite(str(out), np.vstack([head, grid]))
        print("wrote", out)
    return rows


def error_plots(rows: list[dict], seq: Path, out: Path, n_depth: int = 40) -> None:
    depth_model = dep.DepthAnythingV2Metric()
    rgbs = {p.stem: p for p in (seq / "rgb").glob("*.jpg")}

    per_joint = np.stack([r["err"] for r in rows])
    kconf = np.stack([r["kconf"] for r in rows])

    e3d, epa, scales = [], [], []
    for r in rows[:n_depth]:
        img = cv2.imread(str(rgbs[r["frame"]]))
        dm = depth_model(img)
        z = dep.sample_depth(dm, r["pred_uv"])
        gtK = np.array([[615.41, 0, 310.5], [0, 614.58, 238.8], [0, 0, 1]], np.float32)
        pts = dep.unproject(r["pred_uv"], z, gtK)
        span = np.linalg.norm(pts[12] - pts[0])
        s = dep.ADULT_HAND_SPAN_M / max(span, 1e-6)
        pts = dep.unproject(r["pred_uv"], z * s, gtK)
        scales.append(s)
        e3d.append(np.linalg.norm(pts - r["gt3d"], axis=1) * 1000)
        epa.append(np.linalg.norm(procrustes_align(pts, r["gt3d"]) - r["gt3d"], axis=1) * 1000)
    e3d, epa = np.stack(e3d), np.stack(epa)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8), facecolor="white")

    ax = axes[0, 0]
    order = np.argsort(-per_joint.mean(0))
    ax.barh([JOINT_NAMES[i] for i in order], per_joint.mean(0)[order], color="tab:blue")
    ax.invert_yaxis(); ax.set_xlabel("2D error (px)")
    ax.set_title("which joints the detector gets wrong", fontsize=10)

    ax = axes[0, 1]
    ax.hist(per_joint.ravel(), bins=40, color="tab:blue", alpha=0.85)
    ax.axvline(per_joint.mean(), c="k", ls="--", lw=1, label=f"mean {per_joint.mean():.1f} px")
    ax.set_xlabel("2D error (px)"); ax.set_title("2D error distribution", fontsize=10); ax.legend(fontsize=8)

    ax = axes[0, 2]
    ax.scatter(kconf.ravel(), per_joint.ravel(), s=4, alpha=0.3, color="tab:purple")
    ax.set_xlabel("keypoint confidence"); ax.set_ylabel("2D error (px)")
    ax.set_title("does confidence predict error?", fontsize=10)
    c = np.corrcoef(kconf.ravel(), per_joint.ravel())[0, 1]
    ax.annotate(f"r = {c:+.2f}", (0.05, 0.9), xycoords="axes fraction", fontsize=10)

    ax = axes[1, 0]
    ax.hist(e3d.ravel(), bins=40, color="tab:red", alpha=0.8, label=f"absolute, mean {e3d.mean():.0f} mm")
    ax.hist(epa.ravel(), bins=40, color="tab:green", alpha=0.8, label=f"Procrustes, mean {epa.mean():.0f} mm")
    ax.set_xlabel("3D joint error (mm)"); ax.legend(fontsize=8)
    ax.set_title("absolute 3D fails, relative pose survives", fontsize=10)

    ax = axes[1, 1]
    ax.hist(np.array(scales), bins=20, color="tab:orange", alpha=0.85)
    ax.axvline(1.0, c="k", ls="--", lw=1, label="no correction")
    ax.set_xlabel("depth scale factor our estimator applies")
    ax.set_title("scale correction demanded per frame", fontsize=10); ax.legend(fontsize=8)

    ax = axes[1, 2]
    r0 = rows[len(rows) // 2]
    img = cv2.imread(str(rgbs[r0["frame"]]))
    dm = depth_model(img)
    im = ax.imshow(dm, cmap="turbo")
    ax.scatter(r0["gt_uv"][:, 0], r0["gt_uv"][:, 1], s=16, c="lime", label="GT")
    ax.scatter(r0["pred_uv"][:, 0], r0["pred_uv"][:, 1], s=16, c="orange", label="pred")
    plt.colorbar(im, ax=ax, fraction=0.045, label="m")
    ax.set_title(f"monocular depth, frame {r0['frame']}", fontsize=10)
    ax.legend(fontsize=8); ax.axis("off")

    for a in axes.ravel()[:5]:
        a.grid(alpha=0.25)
    fig.suptitle("HO-3D ground-truth evaluation of the WiLoR detector plus monocular depth lifting",
                 fontsize=12)
    fig.tight_layout(); fig.savefig(out, dpi=110, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seq", default="../data/ho3d/train/ABF12")
    a.add_argument("--n", type=int, default=60)
    args = a.parse_args()
    seq = Path(args.seq)
    rows = overlay_panel(seq, Path("../../experiments/04_training_contamination/figures/28_ho3d_gt_vs_pred.png"))
    if rows:
        error_plots(rows[:args.n], seq, Path("../../experiments/04_training_contamination/figures/29_ho3d_error_analysis.png"))
