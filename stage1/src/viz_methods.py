"""Per-approach visuals for the HO-3D comparison, written into images/<method>/."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

IMG = Path(__file__).resolve().parents[2] / "images"
JOINTS = ["wrist", "thm1", "thm2", "thm3", "THMtip", "idx1", "idx2", "idx3", "IDXtip",
          "mid1", "mid2", "mid3", "MIDtip", "rng1", "rng2", "rng3", "RNGtip",
          "pky1", "pky2", "pky3", "PKYtip"]
EDGES = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),
         (9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]


def inpaint_figures(npz_path: Path) -> None:
    d = np.load(npz_path)
    lm, inferred, gt, lifted, conf = (d["landmarks"], d["inferred"], d["gt"],
                                      d["lifted"], d["conf"])
    out_dir = IMG / "inpaint"
    out_dir.mkdir(parents=True, exist_ok=True)

    # per-joint error, separated into joints the detector saw and joints it did not
    def err(pred):
        return np.linalg.norm(pred - gt, axis=-1) * 1000
    e_lift, e_fit = err(lifted), err(lm)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), facecolor="white")
    ax = axes[0]
    x = np.arange(21); w = 0.38
    ax.bar(x - w/2, e_lift.mean(0), w, label="depth lifting", color="tab:red", alpha=0.85)
    ax.bar(x + w/2, e_fit.mean(0), w, label="after MANO inpainting", color="tab:green", alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(JOINTS, rotation=90, fontsize=7)
    ax.set_ylabel("3D error (mm)"); ax.legend(fontsize=8)
    ax.set_title("per-joint error", fontsize=10)

    ax = axes[1]
    occ = inferred
    if occ.any():
        ax.hist(e_lift[occ], bins=30, alpha=0.7, color="tab:red", label=f"occluded, lifted ({e_lift[occ].mean():.0f} mm)")
        ax.hist(e_fit[occ], bins=30, alpha=0.7, color="tab:green", label=f"occluded, inpainted ({e_fit[occ].mean():.0f} mm)")
    ax.hist(e_lift[~occ], bins=30, alpha=0.4, color="0.4", label=f"visible ({e_lift[~occ].mean():.0f} mm)")
    ax.set_xlabel("3D error (mm)"); ax.legend(fontsize=7)
    ax.set_title(f"occluded joints: {occ.sum()} of {occ.size}", fontsize=10)

    ax = axes[2]
    ax.scatter(conf.ravel(), e_lift.ravel(), s=5, alpha=0.25, color="tab:red", label="lifted")
    ax.scatter(conf.ravel(), e_fit.ravel(), s=5, alpha=0.25, color="tab:green", label="inpainted")
    ax.set_xlabel("keypoint confidence"); ax.set_ylabel("3D error (mm)")
    ax.legend(fontsize=8); ax.set_title("error against detector confidence", fontsize=10)
    for a in axes: a.grid(alpha=0.25)
    fig.suptitle("MANO inpainting on HO-3D: fitting the model to confident joints and reading "
                 "the occluded ones off the fit", fontsize=12)
    fig.tight_layout(); fig.savefig(out_dir / "01_inpaint_error.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # skeleton comparison on the frames with the most occlusion
    worst = np.argsort(-inferred.sum(1))[:3]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), facecolor="white")
    for c, t in enumerate(worst):
        for r, (a_, b_, lab) in enumerate([(0, 1, "x-y"), (0, 2, "x-z")]):
            ax = axes[r, c]
            for i, j in EDGES:
                ax.plot([gt[t][i][a_]*100, gt[t][j][a_]*100], [gt[t][i][b_]*100, gt[t][j][b_]*100],
                        color="tab:green", lw=2, alpha=0.9)
                ax.plot([lifted[t][i][a_]*100, lifted[t][j][a_]*100],
                        [lifted[t][i][b_]*100, lifted[t][j][b_]*100], color="tab:red", lw=1.2, alpha=0.7)
                ax.plot([lm[t][i][a_]*100, lm[t][j][a_]*100], [lm[t][i][b_]*100, lm[t][j][b_]*100],
                        color="tab:blue", lw=1.2, alpha=0.8)
            occ_j = np.flatnonzero(inferred[t])
            ax.scatter(lm[t][occ_j][:, a_]*100, lm[t][occ_j][:, b_]*100, s=60,
                       facecolors="none", edgecolors="k", lw=1.2, label="inpainted joints")
            ax.set_aspect("equal"); ax.grid(alpha=0.25)
            if r == 0:
                ax.set_title(f"frame {t}, {inferred[t].sum()} joints occluded", fontsize=9)
            if c == 0:
                ax.set_ylabel(lab, fontsize=10)
            if r == 0 and c == 0:
                ax.legend(fontsize=7)
    fig.suptitle("green = ground truth, red = depth lifting, blue = MANO inpainted "
                 "(circles mark joints the detector could not see)", fontsize=11)
    fig.tight_layout(); fig.savefig(out_dir / "02_inpaint_skeletons.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_dir / "01_inpaint_error.png", "and 02_inpaint_skeletons.png")


def summary_figure(compare_json: Path) -> None:
    data = json.loads(compare_json.read_text())
    s = data["summary"]
    methods = [m for m in ("depth_lift", "inpaint", "wilor_full", "hamer") if m in s]
    labels = {"depth_lift": "depth lifting\n(our pipeline)", "inpaint": "MANO inpainting",
              "wilor_full": "WiLoR-full\n(TRAINED ON HO-3D)", "hamer": "HaMeR"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor="white")
    for ax, key, title in zip(axes, ("rr", "pa"),
                              ("root-relative MPJPE (mm)", "Procrustes-aligned MPJPE (mm)")):
        vals = [s[m][key] for m in methods]
        cols = ["tab:red" if m == "depth_lift" else "tab:green" if m == "inpaint" else "tab:gray"
                for m in methods]
        b = ax.bar([labels[m] for m in methods], vals, color=cols, alpha=0.88)
        ax.bar_label(b, fmt="%.1f", fontsize=9)
        ax.set_title(title, fontsize=10); ax.grid(alpha=0.25, axis="y")
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("HO-3D ABF12, identical frames. Grey bars are contaminated: WiLoR trains on "
                 "HO3D-TRAIN, which contains this sequence.", fontsize=11)
    fig.tight_layout(); fig.savefig(IMG / "30_method_comparison.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("wrote", IMG / "30_method_comparison.png")


if __name__ == "__main__":
    p = Path("../data/out/compare.inpaint.npz")
    if p.exists():
        inpaint_figures(p)
    c = Path("../data/out/compare.json")
    if c.exists():
        summary_figure(c)
