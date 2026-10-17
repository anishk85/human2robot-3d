"""Turn the baseline's per-frame output into the trajectory format the robot study reads.

`robot/feasibility_study.py` expects one `stage1.npz` per clip holding `tcp_pos`, `tcp_rot6d` and
a `valid` mask, which is what the internet-clip pipeline produced. The baseline on our own
recordings writes `frames.json` instead, so this converts it.

Two details matter. The TCP rotation is stored as the 6D Gram-Schmidt representation the rest of
the project uses, not a matrix, because that is what the study's `six_d_to_rot` expects. And frames
where the hand was not reconstructed are written through as invalid rather than dropped, so the
trajectory keeps its timing: a gap that is silently closed up looks like a fast motion to anything
measuring joint jumps.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tcp import tcp_from_hand


def main(src: str, out_root: Path) -> None:
    takes = sorted(Path(src).glob("*_baseline/frames.json"))
    print(f"{len(takes)} takes\n")
    for tp in takes:
        rows = json.loads(tp.read_text())
        name = tp.parent.name[:-9]
        pos, rot6, valid = [], [], []
        for r in rows:
            if r.get("hand") and "joints" in r:
                J = np.asarray(r["joints"], np.float32)
                p, R, _ = tcp_from_hand(J, 0.015, 0.095)
                pos.append(p)
                rot6.append(R[:, :2].T.reshape(-1))     # 6D: first two columns, row-major
                valid.append(True)
            else:
                pos.append(np.zeros(3, np.float32))
                rot6.append(np.zeros(6, np.float32))
                valid.append(False)
        pos = np.asarray(pos, np.float32)
        rot6 = np.asarray(rot6, np.float32)
        valid = np.asarray(valid, bool)
        d = out_root / name
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "stage1.npz", tcp_pos=pos, tcp_rot6d=rot6, valid=valid)
        span = (pos[valid].max(0) - pos[valid].min(0)) * 100 if valid.any() else np.zeros(3)
        print(f"  {name:28} {valid.sum():3d}/{len(valid):3d} valid   "
              f"workspace {span[0]:.0f} x {span[1]:.0f} x {span[2]:.0f} cm")
    print(f"\nwrote stage1.npz under {out_root}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("src", nargs="?", default="../../Dataset")
    a.add_argument("--out", default="../data/out")
    args = a.parse_args()
    main(args.src, Path(args.out))
