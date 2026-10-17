"""
Score a candidate grasp by trying it: close, lift, shake, see if it holds.

Video2Sim2Real validates every synthesised grasp with a simulated lift-and-shake
before it is ever used, and that is the module this pipeline was missing. The
flask run needed its grip force raised 12 -> 45 N, and the only reason that was
found is that the bottle visibly rolled off the table in a rendered video. The
same slip is detectable in two seconds of physics: holding against gravity needs
m*g/(2*mu), but holding through a TRANSPORT needs enough to survive lateral
acceleration, and a smooth cylinder rolls out of a two-point grasp where a box
does not.

The test reports the drift of the object IN THE GRIPPER's frame, not in world
coordinates: the object is supposed to move during a lift, and what matters is
whether it moves relative to the fingers.
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
import pinocchio as pin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import collision, control, ik, robot_model as rm  # noqa: E402
from scripts.cardbox_scene import CardboxScene  # noqa: E402

R_TOPDOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def rel_pose(scene, prop):
    """Object position expressed in the gripper frame."""
    p, _ = scene.body_pose(prop)
    t, R = scene.site(scene.tcp_site)
    return R.T @ (p - t)


def trial(scene, arm, cm, prop, force, lift=0.15, shake_deg=25.0, cycles=3,
          settle=0.4, verbose=False):
    """
    One grasp attempt. Returns (held, max_drift_mm, lifted_cm).

    Sequence: settle, descend onto the object, close at `force`, lift, then
    shake the wrist about its own axis. The shake is what separates a grasp
    that merely survives a slow lift from one that survives being carried.
    """
    scene.reset()
    dt = scene.model.opt.timestep
    ctl = control.PDGravity(arm, kp=400.0, kd=40.0)

    p0, _ = scene.body_pose(prop)
    grasp = pin.SE3(R_TOPDOWN, p0 - R_TOPDOWN @ scene.tcp_off)
    res = ik.solve_collision_free(arm, grasp, cm, n_starts=24)
    if not res.success:
        return False, float("nan"), 0.0, "grasp pose unreachable"
    up = pin.SE3(R_TOPDOWN, p0 + [0, 0, lift] - R_TOPDOWN @ scene.tcp_off)
    res_up = ik.solve_collision_free(arm, up, cm, n_starts=24, prefer_near=res.q)
    if not res_up.success:
        return False, float("nan"), 0.0, "lift pose unreachable"

    def run(n, q_of_k, close):
        for k in range(n):
            tau = ctl.tau(scene.q, scene.dq, q_of_k(k), np.zeros(6), np.zeros(6), dt)
            if close:
                scene.grip(1.0, force=force)
                scene.step(tau)
            else:
                scene.step(tau, close=0.0)

    scene.data.qpos[scene.arm_q] = res.q
    mujoco.mj_forward(scene.model, scene.data)
    run(int(settle / dt), lambda k: res.q, False)
    run(int(0.5 / dt), lambda k: res.q, True)          # close
    ref = rel_pose(scene, prop)

    n = int(1.2 / dt)
    run(n, lambda k: res.q + (res_up.q - res.q) * (k + 1) / n, True)
    drift = [np.linalg.norm(rel_pose(scene, prop) - ref)]
    lifted = scene.body_pose(prop)[0][2] - p0[2]

    # shake: wrist_3 back and forth, which is the cheapest way to apply lateral
    # acceleration without moving the arm out of its validated configuration
    amp = np.deg2rad(shake_deg)
    per = int(0.5 / dt)
    for c in range(cycles * 2):
        tgt = res_up.q.copy()
        tgt[5] += amp * (1 if c % 2 == 0 else -1)
        run(per, lambda k, t=tgt: t, True)
        drift.append(np.linalg.norm(rel_pose(scene, prop) - ref))

    d = max(drift) * 1000
    held = d < 25.0 and lifted > 0.6 * lift
    if verbose:
        print(f"    force {force:5.1f} N -> drift {d:6.1f} mm, lifted "
              f"{lifted*100:5.1f} cm, {'HELD' if held else 'slipped'}")
    return held, d, lifted * 100, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--prop", required=True)
    ap.add_argument("--scene-xml", default=None)
    ap.add_argument("--forces", type=float, nargs="+",
                    default=[5, 10, 20, 30, 45, 60, 80])
    a = ap.parse_args()

    arm = rm.load("ur5e")
    cm = collision.load(arm, a.scene)
    xml = Path(a.scene_xml) if a.scene_xml else ROOT / f"robots/ur5e/scene_{a.scene}.xml"
    scene = CardboxScene(scene=xml)
    print(f"grasp validation on '{a.prop}' in {xml.name}")
    print(f"  end-effector: {'Robotiq 2F-85' if scene.robotiq else 'simple jaw'}, "
          f"stroke {scene.stroke*1000:.0f} mm")

    ok = []
    for f in a.forces:
        held, d, lifted, err = trial(scene, arm, cm, a.prop, f, verbose=True)
        if err:
            print(f"    {err}")
            break
        if held:
            ok.append((f, d))
    if ok:
        f, d = min(ok, key=lambda x: x[0])
        print(f"\nsmallest force that holds: {f:.0f} N  (drift {d:.1f} mm)")
        print("use --grip-force with this value")
    else:
        print("\nno tested force holds this grasp -- the grasp POSE is wrong, "
              "not the force")


if __name__ == "__main__":
    main()
