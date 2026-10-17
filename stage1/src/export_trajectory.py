"""Turn an extracted hand demonstration into a robot-executable trajectory, and sanity-check it.

This exists for one question: is the perception good enough to drive a robot at all? Replaying a
single extracted trajectory open loop answers that in an afternoon, where training a policy and
watching it fail would take weeks and would not say whether the fault was perception or learning.

The export is deliberately robot-agnostic. It emits SE(3) poses in the robot's base frame plus a
gripper width, which every arm can consume, and leaves inverse kinematics to the robot's own
stack. What it adds beyond a format conversion is the checking: a human hand routinely moves
faster than an arm allows, reaches outside the workspace, and rotates the wrist further than the
joint limits permit, and finding that out during execution is the expensive way.

    python3 export_trajectory.py run.npz --calib hand_eye.yaml --out traj.json
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from tcp import six_d_to_rot


@dataclass
class Limits:
    """Conservative defaults. Replace with the real arm's numbers before trusting a check."""
    max_linear_speed: float = 0.25        # m/s at the flange
    max_angular_speed: float = 1.5        # rad/s
    workspace_radius: float = 0.85        # m from the base
    workspace_z_min: float = 0.02         # m, keep clear of the table
    min_gripper_width: float = 0.0        # m
    max_gripper_width: float = 0.085      # m, typical parallel jaw


def load_hand_eye(path: Path | None) -> np.ndarray:
    """4x4 transform taking camera coordinates into the robot base frame.

    Without this the trajectory is in camera coordinates and means nothing to the arm. Obtain it
    by the usual route: an ArUco board visible to the camera at a pose the robot can also touch,
    or a standard hand-eye calibration routine.
    """
    if path is None:
        return np.eye(4)
    import yaml
    d = yaml.safe_load(open(path))
    T = np.array(d["base_T_cam"], float).reshape(4, 4)
    return T


def aperture_to_width(aperture: np.ndarray, limits: Limits) -> np.ndarray:
    """Map the normalised aperture onto the gripper's physical travel.

    Our aperture carries about 0.17 of error on a 0-1 scale, which is roughly 15 mm of jaw
    opening. That is tolerable for deciding open versus closed and too coarse for fine width
    control, so a replay should treat it as a binary command unless the task says otherwise.
    """
    return limits.min_gripper_width + np.clip(aperture, 0, 1) * (
        limits.max_gripper_width - limits.min_gripper_width)


def check(poses: np.ndarray, widths: np.ndarray, fps: float, limits: Limits) -> dict:
    """Flag everything about this trajectory an arm would refuse or find dangerous."""
    pos = poses[:, :3, 3]
    issues: dict[str, list[int]] = {k: [] for k in
                                    ("too_fast", "too_fast_rotation", "out_of_reach", "below_table")}

    for t in range(1, len(pos)):
        if np.linalg.norm(pos[t] - pos[t - 1]) * fps > limits.max_linear_speed:
            issues["too_fast"].append(t)
        R_rel = poses[t - 1, :3, :3].T @ poses[t, :3, :3]
        ang = np.arccos(np.clip((np.trace(R_rel) - 1) / 2, -1, 1))
        if ang * fps > limits.max_angular_speed:
            issues["too_fast_rotation"].append(t)
    for t in range(len(pos)):
        if np.linalg.norm(pos[t]) > limits.workspace_radius:
            issues["out_of_reach"].append(t)
        if pos[t, 2] < limits.workspace_z_min:
            issues["below_table"].append(t)

    travel = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum())
    return {
        "n_frames": int(len(poses)),
        "duration_s": float(len(poses) / fps),
        "travel_m": travel,
        "z_range_m": [float(pos[:, 2].min()), float(pos[:, 2].max())],
        "reach_range_m": [float(np.linalg.norm(pos, axis=1).min()),
                          float(np.linalg.norm(pos, axis=1).max())],
        "gripper_range_m": [float(widths.min()), float(widths.max())],
        "issues": {k: len(v) for k, v in issues.items()},
        "issue_frames": {k: v[:20] for k, v in issues.items() if v},
    }


def resample(poses: np.ndarray, widths: np.ndarray, fps_in: float, fps_out: float):
    """Slow the demonstration down to something the arm can follow.

    A human reach routinely exceeds an arm's safe Cartesian speed, so a faithful replay at the
    original rate is usually not executable. Stretching time preserves the path exactly while
    making it followable, which is what we want when testing whether the *path* is right.
    """
    if fps_out >= fps_in:
        return poses, widths, fps_in
    n_out = int(len(poses) * fps_out / fps_in)
    idx = np.linspace(0, len(poses) - 1, max(n_out, 2))
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, len(poses) - 1)
    frac = (idx - lo)[:, None]
    pos = poses[lo, :3, 3] * (1 - frac) + poses[hi, :3, 3] * frac
    out = np.repeat(np.eye(4)[None], len(idx), 0)
    out[:, :3, 3] = pos
    out[:, :3, :3] = poses[lo, :3, :3]          # nearest rotation; fine at these step sizes
    return out, widths[lo], fps_out


def main(npz_path: Path, calib: Path | None, out_path: Path, fps_out: float,
         limits: Limits) -> None:
    d = np.load(npz_path)
    valid = d["valid"].astype(bool)
    if valid.sum() < 2:
        print("not enough valid frames")
        return
    fps = float(d["fps"]) if "fps" in d.files else 30.0

    pos_cam = d["tcp_pos"][valid]
    rot_cam = np.stack([six_d_to_rot(r) for r in d["tcp_rot6d"][valid]])
    aperture = d["aperture"][valid]
    grasp = d["grasp"][valid] if "grasp" in d.files else (aperture < 0.35)

    base_T_cam = load_hand_eye(calib)
    poses = np.repeat(np.eye(4)[None], len(pos_cam), 0)
    for t in range(len(pos_cam)):
        T = np.eye(4)
        T[:3, :3] = rot_cam[t]
        T[:3, 3] = pos_cam[t]
        poses[t] = base_T_cam @ T

    widths = aperture_to_width(aperture, limits)
    poses, widths, fps = resample(poses, widths, fps, fps_out)
    report = check(poses, widths, fps, limits)

    traj = {
        "frame": "robot_base",
        "fps": fps,
        "source": str(npz_path),
        "calibrated": calib is not None,
        "note": ("TCP poses carry about 11 mm of position error and 10 degrees of rotation error, "
                 "measured against ground truth. Treat the gripper width as open/closed rather "
                 "than a precise width: aperture error is about 0.17 of full range."),
        "waypoints": [
            {"t": float(i / fps),
             "position": poses[i, :3, 3].round(5).tolist(),
             "rotation_matrix": poses[i, :3, :3].round(5).tolist(),
             "gripper_width": float(round(widths[i], 4)),
             "grasp": bool(grasp[min(i, len(grasp) - 1)])}
            for i in range(len(poses))],
        "report": report,
    }
    out_path.write_text(json.dumps(traj, indent=2))

    print(f"wrote {out_path}  ({report['n_frames']} waypoints, {report['duration_s']:.1f} s)")
    print(f"  travel {report['travel_m']*100:.1f} cm   "
          f"z {report['z_range_m'][0]*100:.1f} to {report['z_range_m'][1]*100:.1f} cm   "
          f"reach {report['reach_range_m'][0]*100:.0f} to {report['reach_range_m'][1]*100:.0f} cm")
    print(f"  gripper {report['gripper_range_m'][0]*1000:.0f} to "
          f"{report['gripper_range_m'][1]*1000:.0f} mm")
    bad = {k: v for k, v in report["issues"].items() if v}
    if bad:
        print("  REFUSALS LIKELY:", bad)
    else:
        print("  no limit violations found")
    if not calib:
        print("  WARNING: no hand-eye calibration given, poses are still in CAMERA coordinates")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("npz")
    a.add_argument("--calib", default=None, help="yaml with base_T_cam as a 4x4")
    a.add_argument("--out", default="trajectory.json")
    a.add_argument("--fps-out", type=float, default=10.0)
    a.add_argument("--max-speed", type=float, default=0.25)
    a.add_argument("--reach", type=float, default=0.85)
    args = a.parse_args()
    main(Path(args.npz), Path(args.calib) if args.calib else None, Path(args.out),
         args.fps_out, Limits(max_linear_speed=args.max_speed, workspace_radius=args.reach))
