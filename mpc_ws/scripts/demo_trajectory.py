"""
Trajectory generation, visualised.

  left   q(t), dq(t), ddq(t), tau(t) for quintic / cubic / trapezoidal
  right  a Cartesian circle traced in MuJoCo, with the arm rendered along it

    python scripts/demo_trajectory.py

Writes data/renders/traj_profiles.png, traj_circle.png, traj_strip.png
"""
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import plant as plant_mod  # noqa: E402
from src import robot_model as rm  # noqa: E402
from src import trajectory as tj  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "data" / "renders"
DT = 1e-3
JOINT = 1          # shoulder_lift — carries the most load, so most interesting


def camera():
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.azimuth, cam.elevation, cam.distance = 140, -18, 1.9
    cam.lookat[:] = [0.0, 0.0, 0.45]
    return cam


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arm = rm.load("ur5e")
    plant = plant_mod.load("ur5e", scene=True)

    q0 = np.array(arm.cfg["postures"]["home"], float)
    qf = q0 + np.array([0.6, -0.4, 0.5, 0.3, -0.5, 0.8])
    T = 2.0

    dq_lim = np.asarray(arm.cfg["limits"]["dq_max"], float)
    trajs = [
        tj.quintic(q0, qf, T, DT),
        tj.cubic(q0, qf, T, DT),
        tj.trapezoidal(q0, qf, dq_lim, np.full(arm.nq, 3.0), DT),
    ]
    colors = {"quintic": "#141416", "cubic": "#C44536", "trapezoidal": "#5B7C99"}

    # ---------------- profiles -------------------------------------------
    fig, ax = plt.subplots(4, 1, figsize=(7.2, 9.0), dpi=130, sharex=True)
    for tr in trajs:
        c = colors[tr.name]
        chk = tj.check_limits(tr, arm)
        ax[0].plot(tr.t, tr.q[:, JOINT], lw=2, color=c, label=tr.name)
        ax[1].plot(tr.t, tr.dq[:, JOINT], lw=2, color=c)
        ax[2].plot(tr.t, tr.ddq[:, JOINT], lw=2, color=c)
        ax[3].plot(tr.t, chk["tau"][:, JOINT], lw=2, color=c)
        print(f"{tr.name:<13} T={tr.duration:.2f}s  peak|dq|={chk['peak_dq']:.2f}  "
              f"peak|ddq|={chk['peak_ddq']:.2f}  peak|tau|={chk['peak_tau']:.1f} N.m  "
              f"tau_viol={chk['tau_violations']}")

    name = arm.model.names[JOINT + 1]
    ax[0].set_ylabel(f"q [rad]")
    ax[1].set_ylabel("dq [rad/s]")
    ax[2].set_ylabel("ddq [rad/s²]")
    ax[3].set_ylabel("τ [N·m]")
    ax[3].set_xlabel("time [s]")
    ax[0].set_title(f"joint '{name}'   —   same move, three timing laws", fontsize=11)
    ax[0].legend(fontsize=9, frameon=False)
    for a in ax:
        a.grid(alpha=.25)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    # annotate the discontinuities, well clear of the curves
    a2 = ax[2]
    lo, hi = a2.get_ylim()
    a2.annotate("cubic: acceleration steps at both ends\n→ commanded torque steps",
                xy=(0.0, trajs[1].ddq[0, JOINT]), xytext=(0.55, lo * 0.78),
                fontsize=8, color="#C44536",
                arrowprops=dict(arrowstyle="->", color="#C44536", lw=1))
    a2.annotate("quintic: starts and ends at zero",
                xy=(0.0, 0.0), xytext=(0.95, hi * 0.72),
                fontsize=8, color="#141416",
                arrowprops=dict(arrowstyle="->", color="#141416", lw=1))
    a2.set_ylim(lo * 1.25, hi * 1.25)

    fig.tight_layout()
    fig.savefig(OUT / "traj_profiles.png")

    # ---------------- cartesian circle ------------------------------------
    pose0 = rm.forward_kinematics(arm, q0)
    center = pose0.translation + np.array([0.12, 0.0, 0.0])
    circ, info = tj.circle(arm, center, 0.12, pose0.rotation, 4.0, DT,
                           q_init=q0, axis=(0, 1, 0))
    chk = tj.check_limits(circ, arm)
    print(f"\ncircle   ik_failures={info['ik_failures']}  "
          f"median {info['median_iters']} iters  "
          f"min manipulability {info['min_manipulability']:.4f}")
    print(f"         peak|dq|={chk['peak_dq']:.2f}  peak|tau|={chk['peak_tau']:.1f} N.m  "
          f"tau_viol={chk['tau_violations']}")

    # where did the tool actually go, according to MuJoCo?
    site = arm.cfg["ee_frame"]
    pts = []
    for k in range(0, len(circ.t), 5):
        plant.set_state(circ.q[k])
        p, _ = plant.site_pose(site)
        pts.append(p)
    pts = np.array(pts)
    radial = np.linalg.norm(pts - center, axis=1)
    print(f"         traced radius {radial.mean():.4f} +/- {radial.std():.5f} m "
          f"(commanded 0.1200)")

    fig2, ax2 = plt.subplots(1, 2, figsize=(11, 4.0), dpi=130)
    ax2[0].plot(pts[:, 0], pts[:, 2], lw=2, color="#141416", label="MuJoCo tool path")
    th = np.linspace(0, 2 * np.pi, 200)
    ax2[0].plot(center[0] + 0.12 * np.cos(th), center[2] + 0.12 * np.sin(th),
                ls="--", lw=1, color="#C44536", label="commanded circle")
    ax2[0].set_aspect("equal"); ax2[0].set_xlabel("x [m]"); ax2[0].set_ylabel("z [m]")
    ax2[0].legend(fontsize=9, frameon=False); ax2[0].grid(alpha=.25)
    ax2[0].set_title("Cartesian circle, executed", fontsize=11)

    for j in range(arm.nq):
        ax2[1].plot(circ.t, circ.q[:, j], lw=1.5, label=f"j{j}")
    ax2[1].set_xlabel("time [s]"); ax2[1].set_ylabel("q [rad]")
    ax2[1].set_title("the joint trajectory that produces it", fontsize=11)
    ax2[1].legend(ncol=3, fontsize=8, frameon=False); ax2[1].grid(alpha=.25)
    for a in ax2:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig2.tight_layout(); fig2.savefig(OUT / "traj_circle.png")

    # ---------------- render the arm along the circle ---------------------
    renderer = mujoco.Renderer(plant.model, 480, 640)
    cam = camera()
    frames = []
    for k in np.linspace(0, len(circ.t) - 1, 6).astype(int):
        plant.set_state(circ.q[k])
        renderer.update_scene(plant.data, camera=cam)
        frames.append(renderer.render())
    renderer.close()

    from PIL import Image
    h, w = frames[0].shape[0], frames[0].shape[1]
    strip = Image.new("RGB", (w * len(frames), h), "white")
    for i, im in enumerate(frames):
        strip.paste(Image.fromarray(im), (i * w, 0))
    strip.save(OUT / "traj_strip.png")
    print(f"\nwrote {OUT}/traj_profiles.png, traj_circle.png, traj_strip.png")


if __name__ == "__main__":
    main()
