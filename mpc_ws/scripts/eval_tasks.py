"""
MPC evaluation tasks — the three cases the literature uses to show what MPC
buys you, each recorded as a side-by-side video.

  A  TORQUE-LIMITED REACH
     A point-to-point move so fast the reference needs ~210 N.m from a 150 N.m
     joint. Computed torque computes that torque and then CLIPS it, which
     silently breaks the feedback linearisation. MPC has tau_max as a hard
     constraint and plans a move the actuators can actually produce.

  B  VELOCITY-LIMITED MOVE
     Same idea one derivative down: the reference demands more joint speed
     than dq_max. A feedback law has no representation of a speed limit.

  C  OBSTACLE AVOIDANCE
     The reference passes straight through a sphere. The tracking controllers
     follow it, because following it is all they do. MPC carries the obstacle
     as a nonlinear constraint over the horizon and goes around while still
     reaching the goal.

Only C needs a new capability; A and B are the SAME controller with the same
constraints, which is the point — one formulation, three different physical
limits, no retuning.

    python scripts/eval_tasks.py --task all
    python scripts/eval_tasks.py --task C --no-video

Writes data/videos/<task>.mp4 and data/videos/<task>_plot.png
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import control as ctl  # noqa: E402
from src import mpc as M  # noqa: E402
from src import plant as pm  # noqa: E402
from src import robot_model as rm  # noqa: E402
from src import trajectory as tj  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "videos"
FPS = 50

OBSTACLE = (np.array([-0.10, 0.62, 0.50]), 0.13)   # centre, radius


def scene_with_sphere(centre, radius) -> Path:
    """Write a scene containing the obstacle, so it appears in the video."""
    import xml.etree.ElementTree as ET
    base = ROOT / "robots/ur5e/scene_torque.xml"
    tree = ET.parse(base)
    world = tree.getroot().find("worldbody")
    body = ET.SubElement(world, "body", {"name": "obstacle",
                                         "pos": " ".join(map(str, centre))})
    ET.SubElement(body, "geom", {
        "name": "obstacle", "type": "sphere", "size": str(radius),
        "rgba": "0.77 0.27 0.21 0.45", "contype": "0", "conaffinity": "0",
        "group": "0"})
    out = ROOT / "robots/ur5e/scene_obstacle.xml"
    ET.indent(tree, space="  ")
    tree.write(out, encoding="unicode")
    return out


def camera():
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.azimuth, cam.elevation, cam.distance = 128, -20, 1.9
    cam.lookat[:] = [-0.1, 0.35, 0.47]
    return cam


def run_ct(plant, arm, traj, tau_max):
    return ctl.run(plant, arm, ctl.ComputedTorque(arm, 20., 1.), traj,
                   tau_max=tau_max, settle=0.6)


def run_mpc(plant, arm, traj, mpc_ctrl, tau_max, settle=0.6):
    dt = plant.model.opt.timestep
    plant.set_state(traj.q[0], traj.dq[0])
    mpc_ctrl.reset()
    log = ctl.ControlLog()
    n = int(round((traj.duration + settle) / dt))
    tau = np.zeros(arm.nq)
    nxt = 0.0
    for k in range(n + 1):
        t = k * dt
        q, dq = plant.q, plant.dq
        if t >= nxt - 1e-12:
            ref = M.reference_window(traj, t, mpc_ctrl.cfg.horizon,
                                     mpc_ctrl.cfg.dt, arm.nq)
            tau = mpc_ctrl(np.concatenate([q, dq]), ref, tau)
            nxt += mpc_ctrl.cfg.dt
        tau_c = np.clip(tau, -tau_max, tau_max)
        q_d, dq_d, _ = traj.at(t)
        log.t.append(t); log.q.append(q); log.dq.append(dq)
        log.q_des.append(q_d); log.tau.append(tau_c); log.tau_unclipped.append(tau)
        plant.step(tau_c)
    return log


def render_pair(scene_path, logs, labels, title, out_mp4, extra=None):
    """Side-by-side video, one controller per pane, with captions."""
    from PIL import Image, ImageDraw
    m = mujoco.MjModel.from_xml_path(str(scene_path))
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, 480, 560)
    cam = camera()

    n = min(len(lg.t) for lg in logs)
    dt = logs[0].t[1] - logs[0].t[0]
    stride = max(int(round((1.0 / FPS) / dt)), 1)
    frames_dir = OUT / "_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for f in frames_dir.glob("*.png"):
        f.unlink()

    idx = 0
    for k in range(0, n, stride):
        panes = []
        for lg, lab in zip(logs, labels):
            d.qpos[:] = lg.q[k]
            d.qvel[:] = 0.0
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera=cam)
            im = Image.fromarray(r.render())
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, im.width, 34], fill=(20, 20, 22))
            dr.text((10, 10), lab, fill=(255, 255, 255))
            if extra:
                dr.text((10, im.height - 22), extra(lab, lg, k), fill=(230, 230, 230))
            panes.append(im)
        W = sum(p.width for p in panes)
        sheet = Image.new("RGB", (W, panes[0].height + 30), "white")
        dr = ImageDraw.Draw(sheet)
        dr.text((10, 8), f"{title}    t = {lg.t[k]:.2f} s", fill=(20, 20, 22))
        x = 0
        for p in panes:
            sheet.paste(p, (x, 30)); x += p.width
        sheet.save(frames_dir / f"f_{idx:05d}.png")
        idx += 1
    r.close()

    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-framerate", str(FPS),
         "-i", str(frames_dir / "f_%05d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out_mp4)],
        check=True)
    for f in frames_dir.glob("*.png"):
        f.unlink()
    print(f"   video -> {out_mp4.relative_to(ROOT)}  ({idx} frames)")


def task_A(arm, tau_max, video=True):
    print("=== A  torque-limited reach (0.15 s)")
    q0 = np.array(arm.cfg["postures"]["home"], float)
    qf = q0 + np.array([0.6, -0.4, 0.5, 0.3, -0.5, 0.8])
    plant = pm.load("ur5e", scene=True)
    dt = plant.model.opt.timestep
    traj = tj.quintic(q0, qf, 0.15, dt)

    log_ct = run_ct(plant, arm, traj, tau_max)
    mpc = M.NMPC(arm, M.MPCConfig(horizon=20, dt=0.02), tau_max=tau_max)
    log_mpc = run_mpc(plant, arm, traj, mpc, tau_max)
    report(arm, tau_max, [("computed torque", log_ct), ("MPC", log_mpc)])
    if video:
        render_pair(ROOT / "robots/ur5e/scene_torque.xml",
                    [log_ct, log_mpc], ["computed torque", "MPC"],
                    "A - torque-limited reach", OUT / "A_torque_limit.mp4",
                    extra=lambda lab, lg, k: f"tau = {np.abs(lg.tau[k]).max():6.1f} N.m")
    return [("computed torque", log_ct), ("MPC", log_mpc)]


def task_B(arm, tau_max, video=True):
    print("=== B  velocity-limited move")
    dq_max = np.asarray(arm.cfg["limits"]["dq_max"], float)
    q0 = np.array(arm.cfg["postures"]["home"], float)
    qf = q0 + np.array([1.4, -0.5, 0.9, 0.4, -0.7, 1.0])
    plant = pm.load("ur5e", scene=True)
    dt = plant.model.opt.timestep
    traj = tj.quintic(q0, qf, 0.6, dt)    # peak dq well above dq_max
    print(f"   reference peak |dq| = {np.abs(traj.dq).max():.2f} rad/s   "
          f"limit {dq_max.max():.2f}")

    log_ct = run_ct(plant, arm, traj, tau_max)
    mpc = M.NMPC(arm, M.MPCConfig(horizon=20, dt=0.02), tau_max=tau_max)
    log_mpc = run_mpc(plant, arm, traj, mpc, tau_max)
    report(arm, tau_max, [("computed torque", log_ct), ("MPC", log_mpc)],
           dq_max=dq_max)
    if video:
        render_pair(ROOT / "robots/ur5e/scene_torque.xml",
                    [log_ct, log_mpc], ["computed torque", "MPC"],
                    "B - velocity limit", OUT / "B_velocity_limit.mp4",
                    extra=lambda lab, lg, k: f"|dq| = {np.abs(lg.dq[k]).max():5.2f} rad/s")
    return [("computed torque", log_ct), ("MPC", log_mpc)]


def task_C(arm, tau_max, video=True):
    print("=== C  obstacle avoidance")
    centre, radius = OBSTACLE
    q0 = np.array(arm.cfg["postures"]["home"], float)

    # Build a reference that drives the tool straight THROUGH the sphere.
    import pinocchio as pin
    from src import ik
    R = rm.forward_kinematics(arm, q0).rotation
    p_start = centre + np.array([-0.30, 0.0, 0.0])
    p_goal = centre + np.array([+0.30, 0.0, 0.0])
    q_s = ik.solve_multistart(arm, pin.SE3(R, p_start), n_starts=10).q
    # CARTESIAN straight line, not a joint-space quintic. A joint-space
    # interpolation between two IK solutions traces a CURVED tool path that
    # merely grazes the sphere, so the controllers barely differ and the
    # comparison shows nothing. A Cartesian line drives the tool through the
    # centre, which is what the task is supposed to test.
    dt0 = pm.load("ur5e").model.opt.timestep
    traj, info = tj.line(arm, p_start, p_goal, R, 2.0, dt0, q_init=q_s)
    print(f"   reference: Cartesian line through the centre "
          f"(IK failures {info['ik_failures']})")

    plant = pm.load("ur5e", scene=True)
    log_ct = run_ct(plant, arm, traj, tau_max)
    # max_iter=20: the obstacle constraint is ACTIVE, and a truncated
    # solve violates it (0.114 m against a 0.130 m radius at max_iter=4).
    mpc = M.NMPC(arm, M.MPCConfig(horizon=20, dt=0.02, obstacle=(centre, radius),
                                  max_iter=20), tau_max=tau_max)
    log_mpc = run_mpc(plant, arm, traj, mpc, tau_max)

    print(f"   {'controller':<18}{'min dist to obstacle':>22}{'final EE err':>14}")
    for lab, lg in [("computed torque", log_ct), ("MPC", log_mpc)]:
        a = lg.arrays()
        d = [np.linalg.norm(rm.forward_kinematics(arm, q).translation - centre)
             for q in a["q"][::5]]
        m = ctl.metrics(lg, arm, tau_max)
        # Tolerance matters: MPC rides exactly ON the constraint boundary, so
        # a strict < flags the correct solution as a violation.
        margin = min(d) - radius
        hit = ("  COLLIDES" if margin < -1e-3
               else ("  on the boundary" if abs(margin) <= 1e-3 else "  clear"))
        print(f"   {lab:<18}{min(d):>18.4f} m  "
              f"{m['final_ee_err']:>14.2e}{hit}")
    print(f"   obstacle radius {radius:.3f} m")

    if video:
        scene = scene_with_sphere(centre, radius)
        def cap(lab, lg, k):
            d = np.linalg.norm(
                rm.forward_kinematics(arm, lg.q[k]).translation - centre)
            return f"dist = {d:5.3f} m" + ("  COLLIDING" if d < radius - 1e-3 else "")
        render_pair(scene, [log_ct, log_mpc], ["computed torque", "MPC + obstacle constraint"],
                    "C - obstacle avoidance", OUT / "C_obstacle.mp4", extra=cap)
    return [("computed torque", log_ct), ("MPC", log_mpc)]


def report(arm, tau_max, logs, dq_max=None):
    print(f"   {'controller':<18}{'EE RMSE':>11}{'final EE':>11}{'settle s':>10}"
          f"{'clip %':>9}{'peak tau':>10}{'peak dq':>10}")
    for lab, lg in logs:
        m = ctl.metrics(lg, arm, tau_max)
        a = lg.arrays()
        pdq = float(np.abs(a["dq"]).max())
        flag = ""
        if dq_max is not None and pdq > dq_max.max() * 1.02:
            flag = "  OVER LIMIT"
        print(f"   {lab:<18}{m['rmse_ee']:>11.2e}{m['final_ee_err']:>11.2e}"
              f"{m['settling_s']:>10.3f}{100 * m['saturated_frac']:>8.1f}%"
              f"{m['peak_tau']:>10.1f}{pdq:>10.2f}{flag}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="all", choices=["A", "B", "C", "all"])
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    arm = rm.load("ur5e")
    tau_max = np.asarray(arm.cfg["limits"]["tau_max"], float)
    video = not args.no_video

    tasks = {"A": task_A, "B": task_B, "C": task_C}
    for name in (["A", "B", "C"] if args.task == "all" else [args.task]):
        tasks[name](arm, tau_max, video)
        print()


if __name__ == "__main__":
    main()
