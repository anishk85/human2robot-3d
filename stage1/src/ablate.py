"""Ablation over stage-1 perception techniques, scored by pose quality.

Runs the same clips under several configurations and tabulates the quality metrics, so a
technique is kept or dropped on evidence rather than on whether it sounds principled.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
from pathlib import Path

import numpy as np
import yaml

import pipeline
from pose_quality import report

VARIANTS = {
    "baseline":      {},
    "tta":           {"hand": {"tta_scales": [320, 384, 460]}},
    "rigid":         {"refine": {"enforce_skeleton": "rigid"}},
}


def merged(base: dict, patch: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in patch.items():
        out[k] = {**out.get(k, {}), **v} if isinstance(v, dict) else v
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("clips", nargs="+")
    a.add_argument("--config", default="../config.yaml")
    a.add_argument("--outroot", default="../data/ablate")
    args = a.parse_args()

    base_cfg = yaml.safe_load(open(args.config))
    rows = []
    for clip in args.clips:
        cp = Path(clip)
        for name, patch in VARIANTS.items():
            out = Path(args.outroot) / f"{cp.stem}__{name}"
            cfg = merged(base_cfg, patch)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                npz = pipeline.run(cp, cfg, out)
                q = report(npz)
            d = np.load(npz)
            q["clip"], q["variant"] = cp.stem, name
            q["valid_frac"] = float(d["valid"].mean())
            q["grasp_frac"] = float(d["grasp"].mean())
            rows.append(q)
            print(f"{cp.stem:26s} {name:13s} valid {q['valid_frac']*100:5.1f}%  "
                  f"jitter {q['jitter_median_palmfrac']*100:5.1f}%  "
                  f"boneCV {q['bone_cv_median']*100:5.1f}%  "
                  f"rot {q['rot_step_median_deg']:4.1f}d  grasp {q['grasp_frac']*100:5.1f}%")

    print("\n=== mean over clips ===")
    for name in VARIANTS:
        sel = [r for r in rows if r["variant"] == name]
        if not sel:
            continue
        print(f"{name:13s} jitter {np.mean([r['jitter_median_palmfrac'] for r in sel])*100:5.1f}%  "
              f"boneCV {np.mean([r['bone_cv_median'] for r in sel])*100:5.1f}%  "
              f"rot {np.mean([r['rot_step_median_deg'] for r in sel]):4.1f}d  "
              f"valid {np.mean([r['valid_frac'] for r in sel])*100:5.1f}%")
