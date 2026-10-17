"""Replay an extracted hand demonstration on the UR5e, in simulation.

This is the cheap test of whether stage-1 perception is good enough to drive a robot at all.
A trajectory extracted from video is solved through inverse kinematics and executed in MuJoCo,
and what comes back is the thing we actually want to know: how much of the demonstrated path the
arm can reproduce, and where it cannot.

Three ways it can fail, and they mean different things:

  unreachable        the hand went where the arm cannot follow. A placement problem, fixed by
                     moving the camera or the workspace, not by better perception.
  IK did not converge the pose is reachable in position but not in orientation, which a 6-DoF
                     arm often cannot satisfy exactly. Usually survivable: see --position-only.
  large tracking error the arm reached for it but the dynamics could not keep up, which means
                     the trajectory needs slowing down rather than fixing.

Run inside the mpc environment:

    source robot/activate.sh
    python robot/replay_demo.py ../stage1/data/out/traj_demo.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pinocchio as pin

import src.ik as ik
import src.robot_model as rm


def load_trajectory(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    d = json.loads(Path(path).read_text())
    wps = d["waypoints"]
    pos = np.array([w["position"] for w in wps], float)
    rot = np.array([w["rotation_matrix"] for w in wps], float)
    grip = np.array([w.get("grasp", False) for w in wps], bool)
    return pos, rot, grip, float(d.get("fps", 10.0))


def fit_into_workspace(pos: np.ndarray, centre: np.ndarray, scale: float) -> np.ndarray:
    """Place the demonstration where the arm can actually reach it.

    Without hand-eye calibration the trajectory sits in camera coordinates, which for our clips
    is over a metre from the origin and entirely outside a UR5e's envelope. Recentring preserves
    the *shape* of the motion, which is what this test is about, and leaves absolute placement to
    the calibration step that a real rig would provide.
    """
    rel = pos - pos.mean(0)
    return centre + rel * scale


def main(traj_path: Path, position_only: bool, centre: np.ndarray, scale: float,
         simulate: bool, out_path: Path | None) -> None:
    arm = rm.load("ur5e")
    pos, rot, grip, fps = load_trajectory(traj_path)
    print(f"{len(pos)} waypoints at {fps:g} fps, {len(pos)/fps:.1f} s")
    print(f"raw extent: x {pos[:,0].min():+.2f}..{pos[:,0].max():+.2f}  "
          f"y {pos[:,1].min():+.2f}..{pos[:,1].max():+.2f}  "
          f"z {pos[:,2].min():+.2f}..{pos[:,2].max():+.2f} m")

    pos_fit = fit_into_workspace(pos, centre, scale)
    print(f"placed at: x {pos_fit[:,0].min():+.2f}..{pos_fit[:,0].max():+.2f}  "
          f"y {pos_fit[:,1].min():+.2f}..{pos_fit[:,1].max():+.2f}  "
          f"z {pos_fit[:,2].min():+.2f}..{pos_fit[:,2].max():+.2f} m\n")

    qs, solved, pos_err, rot_err = [], [], [], []
    q_seed = None
    for t in range(len(pos_fit)):
        target = pin.SE3(rot[t], pos_fit[t])
        res = ik.solve(arm, target, q_init=q_seed, position_only=position_only)
        q_seed = res.q
        qs.append(res.q)
        solved.append(bool(res.success))
        e = ik.pose_error(arm, res.q, target)
        pos_err.append(float(np.linalg.norm(e[:3])))
        rot_err.append(float(np.linalg.norm(e[3:])))

    qs = np.array(qs)
    solved = np.array(solved)
    pos_err = np.array(pos_err) * 1000
    rot_err = np.degrees(np.array(rot_err))

    print(f"IK converged on {solved.sum()}/{len(solved)} waypoints "
          f"({solved.mean()*100:.0f}%)")
    print(f"  position residual  median {np.median(pos_err):6.2f} mm   max {pos_err.max():7.2f} mm")
    if not position_only:
        print(f"  rotation residual  median {np.median(rot_err):6.2f} deg  max {rot_err.max():7.2f} deg")
    jump = np.linalg.norm(np.diff(qs, axis=0), axis=1)
    print(f"  largest joint jump between waypoints: {np.degrees(jump.max()):.1f} deg "
          f"({'smooth' if np.degrees(jump.max()) < 45 else 'DISCONTINUOUS - IK branch flip'})")

    result = {"waypoints": len(pos), "ik_success_rate": float(solved.mean()),
              "pos_residual_mm": {"median": float(np.median(pos_err)), "max": float(pos_err.max())},
              "rot_residual_deg": {"median": float(np.median(rot_err)), "max": float(rot_err.max())},
              "max_joint_jump_deg": float(np.degrees(jump.max()))}

    if simulate:
        import src.plant as plant
        p = plant.load("ur5e", scene=True)
        p.set_state(qs[0])
        kp, kd = 400.0, 40.0
        dt_cmd = 1.0 / fps
        steps = max(int(dt_cmd / p.model.opt.timestep), 1)
        tracked = []
        for t in range(len(qs)):
            for _ in range(steps):
                q, dq = p.q, p.dq
                tau = kp * (qs[t] - q) - kd * dq + rm.gravity_torque(arm, q)
                p.step(tau)
            xyz, _ = p.site_pose(arm.ee_frame_name if hasattr(arm, "ee_frame_name")
                                 else "attachment_site")
            tracked.append(np.linalg.norm(xyz - pos_fit[t]))
        tracked = np.array(tracked) * 1000
        print(f"\nMuJoCo execution tracking error: median {np.median(tracked):.1f} mm  "
              f"max {tracked.max():.1f} mm")
        result["tracking_mm"] = {"median": float(np.median(tracked)), "max": float(tracked.max())}

    if out_path:
        out_path.write_text(json.dumps(result, indent=2))
        print(f"\nwrote {out_path}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("trajectory")
    a.add_argument("--position-only", action="store_true",
                   help="ignore orientation; a 6-DoF arm often cannot match a human wrist exactly")
    a.add_argument("--centre", nargs=3, type=float, default=[0.45, 0.0, 0.35],
                   help="where to place the demonstration in the robot's workspace")
    a.add_argument("--scale", type=float, default=1.0)
    a.add_argument("--simulate", action="store_true", help="also execute in MuJoCo")
    a.add_argument("--out", default=None)
    args = a.parse_args()
    main(Path(args.trajectory), args.position_only, np.array(args.centre), args.scale,
         args.simulate, Path(args.out) if args.out else None)
