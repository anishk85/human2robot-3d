"""
The full geometric pipeline, end to end:

    IK  ->  RRT-Connect  ->  shortcut  ->  time parameterisation  ->  q(t)
            (which way)      (tidy up)     (how fast)

and then the feasibility question the planner could not answer: is the timed
version actually executable inside the torque limits?

    python scripts/demo_planner.py

Writes data/renders/plan_strip.png, plan_path.png
"""
import os
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import collision as col  # noqa: E402
from src import ik  # noqa: E402
from src import planner as pl  # noqa: E402
from src import plant as plant_mod  # noqa: E402
from src import robot_model as rm  # noqa: E402
from src import trajectory as tj  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "data" / "renders"
SCENE = "table"
DT = 2e-3


def camera():
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.azimuth, cam.elevation, cam.distance = 125, -22, 2.2
    cam.lookat[:] = [-0.1, 0.35, 0.45]
    return cam


def ee_track(arm, qs):
    out = []
    for q in qs:
        out.append(rm.forward_kinematics(arm, q).translation.copy())
    return np.array(out)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    arm = rm.load("ur5e")
    cm = col.load(arm, SCENE)

    q_home = np.array(arm.cfg["postures"]["home"], float)
    R = rm.forward_kinematics(arm, q_home).rotation
    targets = [np.array([-0.46, 0.62, 0.38]), np.array([0.29, 0.62, 0.54])]
    qs = []
    for p in targets:
        r = ik.solve_multistart(arm, pin.SE3(R, p), n_starts=10)
        qs.append(r.q)
    q_start, q_goal = qs

    print(f"straight line in C-space free? "
          f"{cm.edge_is_free(q_start, q_goal, 0.02)}")

    planner = pl.RRTConnect(cm, seed=3)
    res = planner.plan(q_start, q_goal)
    v = planner.verify(res.path, res=planner.edge_res / 5)
    print(f"plan: {res.message}  {res.iterations} iters, {res.n_nodes} nodes, "
          f"{1000 * res.time_s:.0f} ms")
    print(f"      raw {planner.path_length(res.raw_path):.2f} rad "
          f"-> smoothed {planner.path_length(res.path):.2f} rad "
          f"({len(res.path)} waypoints)")
    print(f"      verified={v['all_edges_free']}  "
          f"min clearance {v['min_clearance']:+.3f} m")

    # ---- round the corners before timing it ------------------------------
    # A shortcut path is a polyline. Acceleration goes as curvature x speed^2,
    # and a corner has unbounded curvature, so the sharp path needs 226 N.m
    # even at a 6 s traversal. Blending is collision-checked, so the guarantee
    # survives.
    blended = planner.blend_corners(res.path, radius=0.30)
    vb = planner.verify(blended, res=planner.edge_res / 5)
    print(f"blend: {len(res.path)} -> {len(blended)} waypoints, "
          f"verified={vb['all_edges_free']}, "
          f"min clearance {vb['min_clearance']:+.3f} m")

    # ---- put time on it --------------------------------------------------
    one, zero = np.ones(1), np.zeros(1)
    print("\ntiming the SAME path at different durations:")
    rows = []
    for T in (6.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.7, 0.5):
        traj = tj.reparameterize(blended, tj.quintic(zero, one, T, DT))
        chk = tj.check_limits(traj, arm)
        # does the timed trajectory stay collision-free? (it should: same path)
        free = all(cm.is_free(traj.q[k]) for k in range(0, len(traj.t), 5))
        rows.append((T, chk["peak_dq"], chk["peak_tau"], chk["tau_violations"], free))
        flag = "ok" if chk["tau_violations"] == 0 else "TORQUE LIMIT"
        print(f"   T={T:<4.1f}s  peak|dq|={chk['peak_dq']:5.2f}  "
              f"peak|tau|={chk['peak_tau']:7.1f} N.m  collision-free={free}  {flag}")
    feasible = [r[0] for r in rows if r[3] == 0]
    if feasible:
        print(f"   -> fastest feasible traversal of this path: {min(feasible):.1f} s")
    else:
        print("   -> no tested duration is feasible; slow down or re-plan")

    traj = tj.reparameterize(blended, tj.quintic(zero, one, 3.0, DT))

    # ---- renders ---------------------------------------------------------
    scene_path = rm.ROOT / "robots/ur5e" / f"scene_{SCENE}.xml"
    m = mujoco.MjModel.from_xml_path(str(scene_path))
    d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, 480, 640)
    cam = camera()
    frames = []
    for k in np.linspace(0, len(traj.t) - 1, 6).astype(int):
        d.qpos[:] = traj.q[k]
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        renderer.update_scene(d, camera=cam)
        frames.append(renderer.render())
    renderer.close()

    from PIL import Image
    h, w = frames[0].shape[0], frames[0].shape[1]
    strip = Image.new("RGB", (w * len(frames), h), "white")
    for i, im in enumerate(frames):
        strip.paste(Image.fromarray(im), (i * w, 0))
    strip.save(OUT / "plan_strip.png")

    # ---- plots -----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw_ee = ee_track(arm, [pin.interpolate(arm.model, res.raw_path[k],
                                            res.raw_path[k + 1], a)
                            for k in range(len(res.raw_path) - 1)
                            for a in np.linspace(0, 1, 25)])
    sm_ee = ee_track(arm, traj.q[::10])

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), dpi=130)
    # obstacles in the x-y plane
    scene = cm.scene
    for spec in scene["obstacles"]:
        cx, cy, _ = spec["pos"]
        sx, sy, _ = spec["size"]
        ax[0].add_patch(plt.Rectangle((cx - sx / 2, cy - sy / 2), sx, sy,
                                      facecolor="#C44536" if spec["name"] == "pillar"
                                      else "#D9DBDF", alpha=.75, zorder=1))
    ax[0].plot(raw_ee[:, 0], raw_ee[:, 1], lw=1.2, color="#9AA0A8",
               label="RRT raw", zorder=2)
    ax[0].plot(sm_ee[:, 0], sm_ee[:, 1], lw=2.2, color="#141416",
               label="smoothed", zorder=3)
    ax[0].scatter(*ee_track(arm, [q_start])[0][:2], s=40, color="#141416", zorder=4)
    ax[0].scatter(*ee_track(arm, [q_goal])[0][:2], s=40, facecolor="white",
                  edgecolor="#141416", lw=1.5, zorder=4)
    ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("y [m]")
    ax[0].set_title("tool path, top view", fontsize=11)
    ax[0].legend(fontsize=8, frameon=False); ax[0].set_aspect("equal")
    ax[0].grid(alpha=.25)

    for j in range(arm.nq):
        ax[1].plot(traj.t, traj.q[:, j], lw=1.5, label=f"j{j}")
    ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("q [rad]")
    ax[1].set_title("q(t) after time parameterisation", fontsize=11)
    ax[1].legend(ncol=3, fontsize=7, frameon=False); ax[1].grid(alpha=.25)

    Ts = [r[0] for r in rows]
    taus = [r[2] for r in rows]
    ax[2].loglog(Ts, taus, "o-", color="#141416", lw=1.8, ms=4)
    ax[2].axhline(150, color="#C44536", ls="--", lw=1)
    ax[2].text(0.55, 165, "150 N·m", fontsize=8, color="#C44536")
    ax[2].set_xlabel("traversal duration [s]"); ax[2].set_ylabel("peak |τ| [N·m]")
    ax[2].set_title("same path, different speeds", fontsize=11)
    ax[2].grid(alpha=.25, which="both")
    for a in ax:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "plan_path.png")
    print(f"\nwrote {OUT}/plan_strip.png and plan_path.png")


if __name__ == "__main__":
    main()
