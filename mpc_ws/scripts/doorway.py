"""
The doorway benchmark — the manipulator version of "nav2 clips the frame,
MPPI gets through".

The point is NOT tracking error. It is SUCCESS RATE over randomised trials:

    success  = end-effector reached the goal AND never entered an obstacle
    failure  = collided, or did not arrive

That is the right metric whenever the interesting outcome is binary. Reporting
RMSE here would be meaningless — a controller that drives straight into the
door frame can have excellent tracking error right up to the moment it hits.

SETUP
Two pillars with a gap between them. The end-effector starts on one side and
must reach a goal on the other. The reference handed to every controller is
the straight Cartesian line through the gap — the same reference, for all of
them, every trial. What differs is only what each controller is allowed to
know about the pillars.

    computed torque : nothing. It tracks the reference.
    MPC             : both pillars as hard constraints over the horizon.

Trials randomise the goal height and lateral offset, so the straight line
sometimes passes cleanly through and sometimes clips an edge — exactly the
distribution where a tracker is occasionally lucky and a constrained planner
is not.

    python scripts/doorway.py --trials 20
    python scripts/doorway.py --trials 20 --video

Writes data/doorway.csv, data/videos/doorway.mp4
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin
import sys as _sys

# Pick the GL backend before importing mujoco. "--view" opens a real window,
# so it must NOT use the headless EGL path.
if "--view" in sys.argv:
    os.environ.pop("MUJOCO_GL", None)
else:
    os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import control as ctl  # noqa: E402
from src import ik  # noqa: E402
from src import mpc as M  # noqa: E402
from src import plant as pm  # noqa: E402
from src import robot_model as rm  # noqa: E402
from src import trajectory as tj  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data"
FPS = 50

# Two pillars either side of a gap. Each is a short column of spheres, because
# the MPC constraint is sphere-based (a box has non-smooth corners).
# Placed INSIDE the workspace. The first version sat at y = 0.62 with a
# +0.24 traverse, putting the goal 0.915 m from the shoulder against a
# 0.85 m reach — every trial was silently skipped as IK-infeasible.
GAP_CENTRE = np.array([-0.10, 0.50, 0.46])
# 0.17 was far too generous: the tool cleared both pillars by 0.106 m on
# every trial and BOTH controllers scored 100 %. A benchmark everyone
# passes measures nothing. 0.085 with a wider lateral spread puts the
# straight-line reference through the frame on roughly half the trials.
GAP_HALF = 0.085         # half-width of the opening, metres
PILLAR_R = 0.085
PILLAR_Z = [0.34, 0.46, 0.58]
# MPC plans against INFLATED spheres, success is judged against the true ones.
# Without this MPC rides exactly on the boundary (clearance -1e-4 m) and a
# strict test scores a correct solution as a collision. Same asymmetry as the
# motion planner: a false positive costs efficiency, a false negative is a
# crash, so the controller's geometry is inflated and never deflated.
SAFETY_MARGIN = 0.015


def build_obstacles(margin: float = 0.0):
    obs = []
    for sign in (-1.0, +1.0):
        x = GAP_CENTRE[0] + sign * (GAP_HALF + PILLAR_R)
        for z in PILLAR_Z:
            obs.append((np.array([x, GAP_CENTRE[1], z]), PILLAR_R + margin))
    return obs


def scene_with_obstacles(obs) -> Path:
    import xml.etree.ElementTree as ET
    tree = ET.parse(ROOT / "robots/ur5e/scene_torque.xml")
    world = tree.getroot().find("worldbody")
    for i, (c, r) in enumerate(obs):
        b = ET.SubElement(world, "body", {"name": f"obs{i}",
                                          "pos": " ".join(map(str, c))})
        ET.SubElement(b, "geom", {"name": f"obs{i}", "type": "sphere",
                                  "size": str(r), "rgba": "0.77 0.27 0.21 0.9",
                                  "contype": "0", "conaffinity": "0",
                                  "group": "0"})
    out = ROOT / "robots/ur5e/scene_doorway.xml"
    ET.indent(tree, space="  ")
    tree.write(out, encoding="unicode")
    return out


def camera():
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.azimuth, cam.elevation, cam.distance = 90, -14, 1.75
    cam.lookat[:] = [-0.10, 0.45, 0.47]
    return cam


def min_clearance(arm, qs, obs):
    """Smallest (distance - radius) over the whole run. Negative = collision."""
    worst = 9.9
    for q in qs:
        p = rm.forward_kinematics(arm, q).translation
        for c, r in obs:
            worst = min(worst, float(np.linalg.norm(p - c) - r))
    return worst


def run_ct(plant, arm, traj, tau_max):
    return ctl.run(plant, arm, ctl.ComputedTorque(arm, 20., 1.), traj,
                   tau_max=tau_max, settle=0.4)


def run_mpc(plant, arm, traj, c, tau_max, settle=0.4):
    dt = plant.model.opt.timestep
    plant.set_state(traj.q[0], traj.dq[0]); c.reset()
    log = ctl.ControlLog()
    n = int(round((traj.duration + settle) / dt))
    tau = np.zeros(arm.nq); nxt = 0.0
    for k in range(n + 1):
        t = k * dt
        q, dq = plant.q, plant.dq
        if t >= nxt - 1e-12:
            ref = M.reference_window(traj, t, c.cfg.horizon, c.cfg.dt, arm.nq)
            tau = c(np.concatenate([q, dq]), ref, tau); nxt += c.cfg.dt
        tc = np.clip(tau, -tau_max, tau_max)
        qd, _, _ = traj.at(t)
        log.t.append(t); log.q.append(q); log.dq.append(dq); log.q_des.append(qd)
        log.tau.append(tc); log.tau_unclipped.append(tau)
        plant.step(tc)
    return log


def play_live(arm, obs, logs, labels, realtime=1.0):
    """
    Replay logged runs in an interactive MuJoCo window, one after another.
    Needs a display; use --video for the headless rendering path.
    """
    import time
    import mujoco.viewer
    scene = scene_with_obstacles(obs)
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    with mujoco.viewer.launch_passive(m, d) as v:
        v.cam.azimuth, v.cam.elevation, v.cam.distance = 90, -14, 1.75
        v.cam.lookat[:] = [-0.10, 0.45, 0.47]
        for lab, lg in zip(labels, logs):
            print(f"   playing: {lab}")
            dt = lg.t[1] - lg.t[0]
            t0 = time.time()
            for k in range(len(lg.t)):
                if not v.is_running():
                    return
                d.qpos[:] = lg.q[k]; d.qvel[:] = 0.0
                mujoco.mj_forward(m, d)
                v.sync()
                target = t0 + lg.t[k] / realtime
                sleep = target - time.time()
                if sleep > 0:
                    time.sleep(sleep)
            time.sleep(0.6)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--view", action="store_true",
                    help="replay the illustrative trial in a live MuJoCo window")
    ap.add_argument("--speed", type=float, default=0.5,
                    help="playback rate for --view (0.5 = half speed)")
    args = ap.parse_args()

    arm = rm.load("ur5e")
    tau_max = np.asarray(arm.cfg["limits"]["tau_max"], float)
    obs = build_obstacles()                      # true geometry, for scoring
    obs_mpc = build_obstacles(SAFETY_MARGIN)     # inflated, for the controller
    q_home = np.array(arm.cfg["postures"]["home"], float)
    R = rm.forward_kinematics(arm, q_home).rotation

    plant = pm.load("ur5e", scene=True)
    dt = plant.model.opt.timestep
    mpc = M.NMPC(arm, M.MPCConfig(horizon=20, dt=0.02, obstacles=obs_mpc,
                                  max_iter=25), tau_max=tau_max)

    print(f"doorway: gap half-width {GAP_HALF:.3f} m, {len(obs)} spheres, "
          f"{args.trials} trials")
    print(f"         MPC plans with a {SAFETY_MARGIN * 1000:.0f} mm margin; "
          f"scoring uses the true radii")
    print(f"{'trial':>6}{'goal dz':>9}{'goal dx':>9}"
          f"{'  CT clearance':>16}{'  MPC clearance':>17}{'  CT':>6}{'  MPC':>7}")

    rng = np.random.default_rng(0)
    rows = []
    best_demo = None
    for i in range(args.trials):
        dz = rng.uniform(-0.09, 0.09)
        dx = rng.uniform(-0.16, 0.16)
        p_s = GAP_CENTRE + np.array([dx, -0.20, dz])
        p_g = GAP_CENTRE + np.array([dx, +0.20, dz])
        r_s = ik.solve_multistart(arm, pin.SE3(R, p_s), n_starts=8)
        r_g = ik.solve_multistart(arm, pin.SE3(R, p_g), n_starts=8)
        if not (r_s.success and r_g.success):
            print(f"{i:>6}   skipped: IK infeasible "
                  f"(start {r_s.success}, goal {r_g.success})")
            continue
        traj, info = tj.line(arm, p_s, p_g, R, 2.0, dt, q_init=r_s.q)
        if info["ik_failures"]:
            print(f"{i:>6}   skipped: {info['ik_failures']} IK failures along the line")
            continue

        log_ct = run_ct(plant, arm, traj, tau_max)
        log_mpc = run_mpc(plant, arm, traj, mpc, tau_max)

        res = {}
        for lab, lg in (("CT", log_ct), ("MPC", log_mpc)):
            a = lg.arrays()
            clr = min_clearance(arm, a["q"][::4], obs)
            reached = np.linalg.norm(
                rm.forward_kinematics(arm, a["q"][-1]).translation - p_g) < 0.02
            res[lab] = (clr, clr > 0.0 and reached)
        rows.append(dict(trial=i, dz=dz, dx=dx,
                         ct_clearance=res["CT"][0], ct_ok=res["CT"][1],
                         mpc_clearance=res["MPC"][0], mpc_ok=res["MPC"][1]))
        mark = lambda ok: " PASS" if ok else " FAIL"
        print(f"{i:>6}{dz:>9.3f}{dx:>9.3f}{res['CT'][0]:>16.4f}"
              f"{res['MPC'][0]:>17.4f}{mark(res['CT'][1]):>6}{mark(res['MPC'][1]):>7}")

        # keep the most illustrative trial for the video: CT fails, MPC passes
        if best_demo is None and (not res["CT"][1]) and res["MPC"][1]:
            best_demo = (i, log_ct, log_mpc, res)

    if not rows:
        print("\nno usable trials — check reachability of the gap")
        return
    ct_ok = sum(r["ct_ok"] for r in rows)
    mpc_ok = sum(r["mpc_ok"] for r in rows)
    n = len(rows)
    print()
    print(f"   computed torque   {ct_ok:>3}/{n}  ({100 * ct_ok / max(n,1):.0f} %)")
    print(f"   MPC               {mpc_ok:>3}/{n}  ({100 * mpc_ok / max(n,1):.0f} %)")
    print(f"   worst CT clearance  {min(r['ct_clearance'] for r in rows):+.4f} m")
    print(f"   worst MPC clearance {min(r['mpc_clearance'] for r in rows):+.4f} m")

    import csv
    OUT.mkdir(exist_ok=True)
    with (OUT / "doorway.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\nwrote {OUT / 'doorway.csv'}")

    if best_demo is None:
        if args.video or args.view:
            print("no trial where CT failed and MPC passed — nothing to show")
        return
    i, log_ct, log_mpc, res = best_demo
    print(f"\nillustrative trial: {i}  "
          f"(CT clearance {res['CT'][0]:+.4f}, MPC {res['MPC'][0]:+.4f})")
    if args.video:
        render(arm, obs, log_ct, log_mpc, res, i)
    if args.view:
        play_live(arm, obs, [log_ct, log_mpc],
                  ["computed torque (expect collision)", "MPC + obstacles"],
                  realtime=args.speed)


def render(arm, obs, log_ct, log_mpc, res, trial):
    from PIL import Image, ImageDraw
    scene = scene_with_obstacles(obs)
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, 480, 600)   # 480 = default offscreen framebuffer height
    cam = camera()
    frames_dir = OUT / "videos" / "_f"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for f in frames_dir.glob("*.png"):
        f.unlink()

    n = min(len(log_ct.t), len(log_mpc.t))
    dt = log_ct.t[1] - log_ct.t[0]
    stride = max(int(round((1.0 / FPS) / dt)), 1)
    idx = 0
    for k in range(0, n, stride):
        panes = []
        for lab, lg in (("computed torque", log_ct), ("MPC + obstacles", log_mpc)):
            d.qpos[:] = lg.q[k]; d.qvel[:] = 0.0
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera=cam)
            im = Image.fromarray(r.render()); dr = ImageDraw.Draw(im)
            p = rm.forward_kinematics(arm, lg.q[k]).translation
            clr = min(float(np.linalg.norm(p - c) - rr) for c, rr in obs)
            dr.rectangle([0, 0, im.width, 34], fill=(20, 20, 22))
            dr.text((10, 10), lab, fill=(255, 255, 255))
            txt = f"clearance = {clr:+.3f} m"
            if clr < 0:
                txt += "   COLLISION"
            dr.text((10, im.height - 22), txt,
                    fill=(235, 90, 70) if clr < 0 else (225, 225, 225))
            panes.append(im)
        sheet = Image.new("RGB", (sum(p.width for p in panes),
                                  panes[0].height + 30), "white")
        dr = ImageDraw.Draw(sheet)
        dr.text((10, 8), f"doorway, trial {trial}    "
                         f"same reference, both controllers    "
                         f"t = {log_ct.t[k]:.2f} s", fill=(20, 20, 22))
        x = 0
        for p in panes:
            sheet.paste(p, (x, 30)); x += p.width
        sheet.save(frames_dir / f"f_{idx:05d}.png"); idx += 1
    r.close()

    mp4 = OUT / "videos" / "doorway.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(FPS),
                    "-i", str(frames_dir / "f_%05d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", str(mp4)], check=True)
    for f in frames_dir.glob("*.png"):
        f.unlink()
    print(f"video -> {mp4.relative_to(ROOT)}  ({idx} frames)")


if __name__ == "__main__":
    main()
