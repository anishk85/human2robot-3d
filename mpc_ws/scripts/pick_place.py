"""
Pick and place the reconstructed cardbox with the UR5e, in MuJoCo.

Everything kinematic and dynamic comes from this workspace: IK from src/ik.py,
the joint path from src/trajectory.py, the torques from src/control.py. The
only thing this script adds is the gripper, which the arm model does not know
about, and the stage sequencing.

The box is moved by contact and friction alone -- it is never welded to the
gripper and never teleported -- so a lift that holds is evidence the grasp
actually closed on it.
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
import pinocchio as pin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import control, ik, robot_model as rm, trajectory as tj  # noqa: E402
from scripts.cardbox_scene import CardboxScene  # noqa: E402

# Top-down grasp. Tool z points down; tool x -- the jaw travel axis -- is along
# world y, so the jaws close across the box's 8.64 cm dimension (needs 86.4 mm
# of the 100 mm available).
R_DOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
TCP_OFF = np.array([0.0, 0.0, 0.088])   # tcp site in the attachment_site frame

OPEN, CLOSE_TAU = 0.095, -25.0          # jaw aperture (m) and closing torque (N.m)


def ik_chain(arm, cm, tcp_targets, label=""):
    """IK every waypoint on one branch, warm-starting from the previous solve."""
    qs, prev = [], None
    for name, tcp in tcp_targets:
        tgt = pin.SE3(R_DOWN, np.asarray(tcp) + TCP_OFF)
        r = ik.solve_collision_free(arm, tgt, cm, n_starts=24, prefer_near=prev)
        if not r.success:
            raise RuntimeError(f"{label}{name}: IK failed -- {r.message}")
        e = ik.pose_error(arm, r.q, tgt)
        print(f"  {name:14s} tcp {np.round(tcp, 4)}  "
              f"pos {np.linalg.norm(e[:3])*1000:5.2f} mm  "
              f"rot {np.rad2deg(np.linalg.norm(e[3:])):5.2f} deg  "
              f"manip {r.manipulability:.4f}"
              f"{'  NEAR-SINGULAR' if r.near_singular else ''}")
        qs.append((name, r.q))
        prev = r.q
    return qs


def run(scene, segments, ctl, kp_jaw=600.0, kd_jaw=8.0, fps=30, frames=None,
        cam=None, renderer=None):
    """
    Track a list of (name, Trajectory | hold-duration, jaw-command) stages.

    jaw command is either a target aperture in metres (position-controlled) or
    the string "grip", which applies a constant closing torque so the pads load
    the box instead of chasing a position the box is in the way of.
    """
    dt = scene.model.opt.timestep
    every = max(1, int(round(1.0 / (fps * dt))))
    log = []
    k = 0
    for name, seg, jaw in segments:
        q_hold = scene.q.copy()
        n = int(seg.duration / dt) if isinstance(seg, tj.Trajectory) else int(seg / dt)
        for i in range(n):
            if isinstance(seg, tj.Trajectory):
                q_d, dq_d, ddq_d = seg.at(i * dt)
            else:
                q_d, dq_d, ddq_d = q_hold, np.zeros(6), np.zeros(6)
            tau = ctl.tau(scene.q, scene.dq, q_d, dq_d, ddq_d, dt)
            if jaw == "grip":
                tau_jaw = (CLOSE_TAU, CLOSE_TAU)
            else:
                jq = scene.data.qpos[scene.jaw_q]
                jv = scene.data.qvel[scene.jaw_v]
                tau_jaw = kp_jaw * (jaw / 2 - jq) - kd_jaw * jv
            scene.step(tau, tau_jaw)
            if frames is not None and k % every == 0:
                renderer.update_scene(scene.data, camera=cam)
                frames.append(renderer.render().copy())
            k += 1
        p, _ = scene.body_pose("cardbox")
        tcp, _ = scene.site("tcp")
        log.append((name, p.copy(), tcp.copy(), scene.jaw()))
        print(f"  {name:14s} box {np.round(p, 4)}  tcp {np.round(tcp, 4)}  "
              f"jaw {scene.jaw()*1000:5.1f} mm")
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path)
    ap.add_argument("--place", type=float, nargs=3, default=[-0.12, 0.42, 0.038],
                    help="where the box should end up, in the arm base frame")
    a = ap.parse_args()

    scene = CardboxScene()
    arm = scene.arm
    from src import collision
    cm = collision.load(arm, "cardbox")

    box0, _ = scene.body_pose("cardbox")
    # settle first: the box drops ~3 mm onto the table at t=0
    ctl = control.PDGravity(arm, kp=400.0, kd=40.0)
    run(scene, [("settle", 0.5, OPEN)], ctl)
    box0, _ = scene.body_pose("cardbox")
    place = np.array(a.place)
    print(f"box starts at {np.round(box0, 4)}, goal {np.round(place, 4)}  "
          f"({np.linalg.norm(place[:2]-box0[:2])*100:.1f} cm of transport)")

    print("IK:")
    grasp_z = box0[2]
    plan = ik_chain(arm, cm, [
        ("approach", box0 + [0, 0, 0.16]),
        ("grasp",    [box0[0], box0[1], grasp_z]),
        ("lift",     box0 + [0, 0, 0.16]),
        ("over_goal", [place[0], place[1], box0[2] + 0.16]),
        ("release",  [place[0], place[1], place[2]]),
        ("retreat",  [place[0], place[1], place[2] + 0.16]),
    ])
    q = dict(plan)

    frames, renderer, cam = None, None, None
    if a.video:
        renderer = mujoco.Renderer(scene.model, 720, 1280)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.0, 0.45, 0.05]
        cam.distance, cam.azimuth, cam.elevation = 1.5, 135, -25
        frames = []

    dt = scene.model.opt.timestep
    seq = [
        ("to_approach", tj.quintic(scene.q, q["approach"], 2.0, dt), OPEN),
        ("descend",     tj.quintic(q["approach"], q["grasp"], 1.5, dt), OPEN),
        ("close",       0.8, "grip"),
        ("lift",        tj.quintic(q["grasp"], q["lift"], 1.5, dt), "grip"),
        ("transport",   tj.quintic(q["lift"], q["over_goal"], 2.5, dt), "grip"),
        ("lower",       tj.quintic(q["over_goal"], q["release"], 1.5, dt), "grip"),
        ("open",        0.6, OPEN),
        ("retreat",     tj.quintic(q["release"], q["retreat"], 1.5, dt), OPEN),
        ("rest",        1.0, OPEN),
    ]
    print("execute:")
    log = run(scene, seq, ctl, frames=frames, cam=cam, renderer=renderer)

    by = dict((n, p) for n, p, _, _ in log)
    lifted = by["lift"][2] - box0[2]
    final = by["rest"]
    err = np.linalg.norm(final - place)
    print(f"\nlift height      {lifted*1000:7.1f} mm  "
          f"({'grasp held' if lifted > 0.05 else 'GRASP SLIPPED'})")
    print(f"placement error  {err*1000:7.1f} mm   final {np.round(final, 4)}  "
          f"goal {np.round(place, 4)}")
    print(f"settled on table {'yes' if abs(final[2]-box0[2]) < 0.01 else 'NO, z=' + f'{final[2]:.4f}'}")

    if a.video:
        import imageio.v2 as iio
        a.video.parent.mkdir(parents=True, exist_ok=True)
        iio.mimsave(a.video, frames, fps=30, quality=8)
        print(f"video: {a.video}  ({len(frames)} frames, {len(frames)/30:.1f} s)")


if __name__ == "__main__":
    main()
