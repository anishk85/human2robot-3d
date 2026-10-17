"""Would a perfect rotation estimate make these trajectories executable?

The feasibility study says a UR5e achieves the full 6-DoF pose on 82.4% of waypoints and position
alone on 96.5%, so orientation is what makes a human trajectory infeasible. That leaves the
question the whole project turns on: is that 17.6% caused by *our* rotation error, currently 9.2
degrees, or is the human's approach direction simply outside what the arm can do?

The two answers lead opposite ways. If the failures sit within our error budget, then driving
rotation from 9.2 degrees toward the 0.5 degree floor converts directly into executable
demonstrations, and better estimation is the contribution. If they do not, then rotation accuracy is
the wrong thing to optimise and the contribution has to be about choosing reachable orientations
rather than faithful ones.

The test: for every waypoint that fails under the exact demonstrated orientation, sample
orientations inside a cone of the stated half-angle and ask whether *any* of them is reachable.
Succeeding means a rotation estimate that good would have been enough.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pinocchio as pin

import src.ik as ik
import src.robot_model as rm
from feasibility_study import place, six_d_to_rot

OUT = Path(__file__).resolve().parents[1] / "stage1" / "data" / "out"


def cone_rotations(rng: np.random.Generator, half_angle_deg: float, n: int) -> list[np.ndarray]:
    """Rotations whose angle from identity is at most `half_angle_deg`, roughly uniform."""
    out = []
    for _ in range(n):
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax) + 1e-12
        ang = np.radians(half_angle_deg) * rng.random() ** (1 / 3)
        out.append(pin.exp3(ax * ang))
    return out


def main(centre: np.ndarray, scale: float, pattern: str, budgets: list[float], n_try: int) -> None:
    arm = rm.load_ur5e() if hasattr(rm, "load_ur5e") else rm.load()
    rng = np.random.default_rng(0)
    # Use the same clip selection as the feasibility study: one run per clip, preferring the
    # current best configuration. Including every early pipeline variant pulls the baseline from
    # 82% down to 19%, which measures the old variants rather than the question being asked.
    seen, files = set(), []
    for q in sorted(OUT.glob(f"{pattern}/stage1.npz")):
        stem = q.parent.name
        base = stem
        for suf in ("_wilor4", "_wilor3", "_wilor2", "_wilor", "_auto",
                    "_v8", "_v7", "_v6", "_v5", "_v4", "_v3", "_v2"):
            base = base.replace(suf, "")
        if base in seen or stem == "_smoke":
            continue
        seen.add(base)
        files.append(q)
    print(f"{len(files)} trajectories; cone sizes {budgets} degrees, {n_try} samples each\n")

    totals = {b: [0, 0] for b in budgets}
    grand = [0, 0]
    for f in files:
        d = np.load(f)
        # Only waypoints whose hand reconstruction succeeded. Without this filter the arm is asked
        # to reach poses from frames where there was no usable hand, which are unreachable for
        # reasons that have nothing to do with the question, and the baseline collapses from 82%
        # to 9%.
        valid = d["valid"].astype(bool)
        if valid.sum() < 10:
            continue
        pos = place(d["tcp_pos"][valid], centre, scale)
        rot = np.stack([six_d_to_rot(v) for v in d["tcp_rot6d"][valid]])
        seed = None
        failed = []
        for i in range(len(pos)):
            target = pin.SE3(rot[i], pos[i])
            res = ik.solve(arm, target, q_init=seed)
            seed = res.q          # warm-start from the last pose either way, as the study does
            if not res.success:
                failed.append(i)
        grand[1] += len(pos)
        grand[0] += len(pos) - len(failed)
        if not failed:
            continue
        for b in budgets:
            rescued = 0
            for i in failed:
                for R in cone_rotations(rng, b, n_try):
                    res = ik.solve(arm, pin.SE3(R @ rot[i], pos[i]), q_init=seed)
                    if res.success:
                        rescued += 1
                        break
            totals[b][0] += rescued
            totals[b][1] += len(failed)
        print(f"  {f.parent.name:34s} {len(failed):4d} failed of {len(pos):4d}", flush=True)

    print(f"\nbaseline: {grand[0]}/{grand[1]} waypoints reachable at the demonstrated orientation "
          f"({100*grand[0]/max(grand[1],1):.1f}%)\n")
    print(f"{'rotation budget':>18} {'failures rescued':>20} {'implied success':>18}")
    print("-" * 60)
    for b in budgets:
        got, tot = totals[b]
        if not tot:
            continue
        implied = (grand[0] + got) / grand[1] * 100
        print(f"{b:14.1f} deg {got:>12}/{tot:<6} {implied:16.1f}%")
    print("\nIf a 9 degree cone rescues most failures, our estimation error is the cause and")
    print("improving it pays. If it rescues few, the demonstrated orientations are simply outside")
    print("the arm's reach and rotation accuracy is the wrong thing to optimise.")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--centre", type=float, nargs=3, default=[0.45, 0.0, 0.35])
    a.add_argument("--scale", type=float, default=1.0)
    a.add_argument("--pattern", default="*")
    a.add_argument("--budgets", type=float, nargs="+", default=[2.0, 5.0, 9.2, 20.0, 45.0])
    a.add_argument("--n-try", type=int, default=12)
    args = a.parse_args()
    main(np.array(args.centre), args.scale, args.pattern, args.budgets, args.n_try)
