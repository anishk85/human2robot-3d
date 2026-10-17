"""How much of a human demonstration can a 6-DoF arm actually execute?

Every method we read lists infeasible human trajectories as an open problem and none of them
measures it. We can, because we have extracted trajectories and a UR5e model. For each
demonstration this solves inverse kinematics twice, once demanding the full 6-DoF pose and once
demanding position with a free wrist, and reports where each fails.

The distinction matters for what we train on. If position is reachable almost everywhere and
orientation is not, then conditioning a policy on the full human wrist pose is asking it to learn
targets the robot can never hit, and the right move is to drop or relax orientation rather than to
improve perception.

    source robot/activate.sh
    python robot/feasibility_study.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pinocchio as pin

import src.ik as ik
import src.robot_model as rm

OUT = Path(__file__).resolve().parents[1] / "stage1" / "data" / "out"


def six_d_to_rot(v: np.ndarray) -> np.ndarray:
    a, b = v[:3], v[3:]
    x = a / (np.linalg.norm(a) + 1e-9)
    y = b - np.dot(b, x) * x
    y /= np.linalg.norm(y) + 1e-9
    return np.stack([x, y, np.cross(x, y)], axis=1)


def place(pos: np.ndarray, centre: np.ndarray, scale: float) -> np.ndarray:
    """Recentre into the arm's workspace, preserving the shape of the motion.

    Absolute placement needs hand-eye calibration we do not have yet; what is being tested here
    is whether the *shape* of a human motion is executable, which recentring preserves exactly.
    """
    return centre + (pos - pos.mean(0)) * scale


def study_one(arm, npz_path: Path, centre: np.ndarray, scale: float,
              jump_limit_deg: float = 45.0) -> dict | None:
    d = np.load(npz_path)
    valid = d["valid"].astype(bool)
    if valid.sum() < 10:
        return None
    pos = place(d["tcp_pos"][valid], centre, scale)
    rot = np.stack([six_d_to_rot(r) for r in d["tcp_rot6d"][valid]])

    out = {"clip": npz_path.parent.name, "n": int(len(pos))}
    # Three regimes, not two. The middle one is the point: a parallel-jaw gripper is symmetric
    # about its closing axis and most tasks do not constrain the roll about the approach
    # direction, so freeing that single degree of freedom tests whether the orientation demand
    # that makes trajectories infeasible is a demand the task actually makes.
    for mode, position_only, free_axis in (("full_6dof", False, None),
                                           ("free_spin", False, np.array([0.0, 0.0, 1.0])),
                                           ("position_only", True, None)):
        qs, ok, perr, rerr = [], [], [], []
        seed = None
        for t in range(len(pos)):
            target = pin.SE3(rot[t], pos[t])
            res = ik.solve(arm, target, q_init=seed, position_only=position_only,
                           free_rot_axis=free_axis)
            seed = res.q
            qs.append(res.q)
            ok.append(bool(res.success))
            e = ik.pose_error(arm, res.q, target)
            perr.append(float(np.linalg.norm(e[:3])) * 1000)
            rerr.append(float(np.degrees(np.linalg.norm(e[3:]))))
        qs = np.array(qs)
        jumps = np.degrees(np.linalg.norm(np.diff(qs, axis=0), axis=1))
        out[mode] = {
            "ik_success": float(np.mean(ok)),
            "pos_resid_median_mm": float(np.median(perr)),
            "pos_resid_max_mm": float(np.max(perr)),
            "rot_resid_median_deg": float(np.median(rerr)),
            "rot_resid_max_deg": float(np.max(rerr)),
            "max_joint_jump_deg": float(jumps.max()) if len(jumps) else 0.0,
            "branch_flips": int((jumps > jump_limit_deg).sum()),
        }
    return out


def main(centre: np.ndarray, scale: float, pattern: str, out_path: Path) -> None:
    arm = rm.load("ur5e")
    # one run per clip: prefer the current best configuration where several exist
    seen, paths = set(), []
    for p in sorted(OUT.glob(f"{pattern}/stage1.npz")):
        stem = p.parent.name
        base = (stem.replace("_wilor4", "").replace("_wilor3", "").replace("_wilor2", "")
                    .replace("_wilor", "").replace("_auto", "")
                    .replace("_v8", "").replace("_v7", "").replace("_v6", "").replace("_v5", "")
                    .replace("_v4", "").replace("_v3", "").replace("_v2", ""))
        if base in seen or stem == "_smoke":
            continue
        seen.add(base)
        paths.append(p)

    rows = []
    for p in paths:
        r = study_one(arm, p, centre, scale)
        if r is None:
            continue
        rows.append(r)
        f, po = r["full_6dof"], r["position_only"]
        print(f"{r['clip']:34s} n={r['n']:3d}  "
              f"6dof {f['ik_success']*100:5.1f}% (flips {f['branch_flips']:2d})   "
              f"pos-only {po['ik_success']*100:5.1f}% (flips {po['branch_flips']:2d})")

    if not rows:
        print("no trajectories found")
        return
    f = [r["full_6dof"] for r in rows]
    fs = [r["free_spin"] for r in rows if "free_spin" in r]
    po = [r["position_only"] for r in rows]
    print(f"\n{'':34s} {'IK success':>12} {'branch flips':>14} {'max resid':>12}")
    print("-" * 76)
    print(f"{'full 6-DoF pose':34s} {np.mean([x['ik_success'] for x in f])*100:11.1f}% "
          f"{np.mean([x['branch_flips'] for x in f]):13.1f} "
          f"{np.mean([x['pos_resid_max_mm'] for x in f]):9.0f} mm")
    if fs:
        print(f"{'free spin about the approach axis':34s} "
              f"{np.mean([x['ik_success'] for x in fs])*100:11.1f}% "
              f"{np.mean([x['branch_flips'] for x in fs]):13.1f} "
              f"{np.mean([x['pos_resid_max_mm'] for x in fs]):9.0f} mm")
    print(f"{'position only, free wrist':34s} {np.mean([x['ik_success'] for x in po])*100:11.1f}% "
          f"{np.mean([x['branch_flips'] for x in po]):13.1f} "
          f"{np.mean([x['pos_resid_max_mm'] for x in po]):9.0f} mm")
    if fs:
        a = np.mean([x['ik_success'] for x in f]); b = np.mean([x['ik_success'] for x in fs])
        c = np.mean([x['ik_success'] for x in po])
        if c > a:
            print(f"\nFreeing one rotational degree of freedom recovers "
                  f"{100*(b-a)/(c-a):.0f}% of the gap between demanding the full pose and "
                  f"abandoning orientation altogether.")
    out_path.write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--centre", nargs=3, type=float, default=[0.45, 0.0, 0.35])
    a.add_argument("--scale", type=float, default=1.0)
    a.add_argument("--pattern", default="*")
    a.add_argument("--out", default=str(OUT / "feasibility.json"))
    args = a.parse_args()
    main(np.array(args.centre), args.scale, args.pattern, Path(args.out))
