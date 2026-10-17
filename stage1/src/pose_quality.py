"""Numeric quality report for the tracked hand pose.

Eyeballing overlays catches gross failures, not gradual ones. A hand is a near-rigid linkage,
so its bone lengths should barely change within a clip once scale is fixed; large variation
means the landmark model is guessing, usually because fingers are occluded. These numbers turn
"looks alright" into something we can put in a table and regress against.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (9, 10), (10, 11),
         (11, 12), (13, 14), (14, 15), (15, 16), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13),
         (13, 17)]
BONE_NAMES = ["thumb1", "thumb2", "thumb3", "thumb4", "idx0", "idx1", "idx2", "idx3",
              "mid1", "mid2", "mid3", "ring1", "ring2", "ring3", "pky1", "pky2", "pky3",
              "palm1", "palm2", "palm3"]


def report(npz: Path, out_png: Path | None = None) -> dict:
    d = np.load(npz)
    uv, valid = d["uv"], d["valid"].astype(bool)
    rot6d, pos = d["tcp_rot6d"], d["tcp_pos"]
    fps = float(d["fps"])
    U = uv[valid]
    if len(U) < 5:
        print("too few valid frames"); return {}

    # Bone lengths must be measured in 3D. In the image plane a finger curling toward the
    # camera foreshortens, which changes its projected length without anything being wrong, so
    # a 2D version of this metric reports large "instability" on perfectly good tracking.
    if "xyz_local" in d.files and np.isfinite(d["xyz_local"][valid]).any():
        P = d["xyz_local"][valid]
        palm = np.linalg.norm(P[:, 5] - P[:, 17], axis=1)
        palm[palm < 1e-9] = np.nan
        lens = np.stack([np.linalg.norm(P[:, a] - P[:, b], axis=1) / palm for a, b in BONES], 1)
        space = "3D"
    else:
        palm = np.linalg.norm(U[:, 5] - U[:, 17], axis=1)
        palm[palm < 1e-6] = np.nan
        lens = np.stack([np.linalg.norm(U[:, a] - U[:, b], axis=1) / palm for a, b in BONES], 1)
        space = "2D (projected: foreshortening inflates this)"
    cv_per_bone = np.nanstd(lens, 0) / np.nanmean(lens, 0)

    # implausible frames: any bone more than 25% off its own clip median
    med = np.nanmedian(lens, 0)
    dev = np.abs(lens - med) / med
    bad_frac = float((dev.max(1) > 0.25).mean())

    # high-frequency landmark jitter: deviation from a 3-frame moving average, in palm widths
    palm2d = np.linalg.norm(U[:, 5] - U[:, 17], axis=1)
    palm2d[palm2d < 1e-6] = np.nan
    sm = np.stack([np.convolve(U[:, j, k] / palm2d, np.ones(3) / 3, "same")
                   for j in range(21) for k in range(2)], 1).reshape(len(U), 21, 2)
    jitter = np.linalg.norm(U / palm2d[:, None, None] - sm, axis=2)[1:-1]

    # TCP orientation stability: angle between consecutive frames
    from tcp import six_d_to_rot
    Rs = [six_d_to_rot(r) for r in rot6d[valid]]
    ang = np.array([np.degrees(np.arccos(np.clip((np.trace(Rs[i].T @ Rs[i + 1]) - 1) / 2, -1, 1)))
                    for i in range(len(Rs) - 1)])

    r = dict(
        frames=int(valid.sum()),
        bone_cv_median=float(np.median(cv_per_bone)),
        bone_cv_worst=float(cv_per_bone.max()),
        worst_bone=BONE_NAMES[int(np.argmax(cv_per_bone))],
        implausible_frame_frac=bad_frac,
        jitter_median_palmfrac=float(np.median(jitter)),
        jitter_p95_palmfrac=float(np.percentile(jitter, 95)),
        rot_step_median_deg=float(np.median(ang)) if len(ang) else float("nan"),
        rot_step_p95_deg=float(np.percentile(ang, 95)) if len(ang) else float("nan"),
    )

    print(f"\n=== pose quality: {npz.parent.name} ===")
    print(f"  valid frames            {r['frames']}")
    print(f"  bone-length CV [{space}]  median {r['bone_cv_median']*100:.1f}%  "
          f"worst {r['bone_cv_worst']*100:.1f}% ({r['worst_bone']})")
    print(f"  implausible frames      {r['implausible_frame_frac']*100:.1f}% (a bone >25% off its median)")
    print(f"  landmark jitter         median {r['jitter_median_palmfrac']*100:.1f}% of palm width, "
          f"p95 {r['jitter_p95_palmfrac']*100:.1f}%")
    print(f"  TCP rotation per frame  median {r['rot_step_median_deg']:.1f} deg, "
          f"p95 {r['rot_step_p95_deg']:.1f} deg")
    checks = {
        "bone lengths stable (median CV < 12%)": r["bone_cv_median"] < 0.12,
        "few implausible frames (< 15%)": r["implausible_frame_frac"] < 0.15,
        "jitter small (median < 5% palm)": r["jitter_median_palmfrac"] < 0.05,
        "orientation smooth (median < 8 deg/frame)": r["rot_step_median_deg"] < 8.0,
    }
    for k, ok in checks.items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {k}")
    r["checks"] = checks

    if out_png:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), facecolor="white")
        ax = axes[0]
        order = np.argsort(-cv_per_bone)
        ax.barh([BONE_NAMES[i] for i in order], cv_per_bone[order] * 100, color="tab:blue")
        ax.axvline(12, ls="--", c="k", lw=1)
        ax.set_xlabel("bone-length CV (%)"); ax.invert_yaxis()
        ax.set_title("which bones are unstable\n(dashed = 12% tolerance)", fontsize=10)

        ax = axes[1]
        ax.plot(dev.max(1) * 100, lw=1, color="tab:red")
        ax.axhline(25, ls="--", c="k", lw=1)
        ax.set_xlabel("valid frame"); ax.set_ylabel("worst bone deviation (%)")
        ax.set_title("per-frame plausibility\n(spikes = occluded fingers guessed)", fontsize=10)

        ax = axes[2]
        ax.hist(ang, bins=24, color="tab:purple", alpha=0.85)
        ax.axvline(8, ls="--", c="k", lw=1)
        ax.set_xlabel("TCP rotation between frames (deg)"); ax.set_ylabel("steps")
        ax.set_title("orientation stability", fontsize=10)
        for a_ in axes:
            a_.grid(alpha=0.25)
        fig.suptitle(f"hand pose quality, {npz.parent.name} ({r['frames']} frames @ {fps:.0f} fps)",
                     fontsize=12)
        fig.tight_layout(); fig.savefig(out_png, dpi=110, bbox_inches="tight"); plt.close(fig)
        print(f"  wrote {out_png}")
    return r


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("npz", nargs="+"); a.add_argument("--png", action="store_true")
    args = a.parse_args()
    for pth in args.npz:
        pp = Path(pth)
        report(pp, pp.parent / f"{pp.parent.name}_quality.png" if args.png else None)
