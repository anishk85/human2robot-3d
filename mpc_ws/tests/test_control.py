"""
Validate the tracking controllers — and in particular, test the claim that
computed torque linearises the dynamics.

  1. error dynamics   does the error really obey  e_ddot + Kd e_dot + Kp e = 0?
  2. pole placement   does changing wn change settling time as 4.6/(zeta*wn)?
  3. decoupling       does perturbing joint j leave the other joints alone?
  4. ranking          PID < PD+gravity < computed torque on the same task
  5. saturation       is clipping detected and reported, not hidden?

(1) and (3) are the interesting ones. They are the difference between "the
textbook says this is linear" and "this implementation is linear".

    python tests/test_control.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import control as ctl
from src import plant as plant_mod
from src import robot_model as rm
from src import trajectory as tj


def hold_traj(q0, duration, dt):
    """A trajectory that does nothing: stay at q0. Isolates the regulator."""
    t = np.arange(0.0, duration + dt, dt)
    q = np.tile(np.asarray(q0, float), (len(t), 1))
    z = np.zeros_like(q)
    return tj.Trajectory(t, q, z, z, "hold")


def main() -> int:
    arm = rm.load("ur5e")
    plant = plant_mod.load("ur5e")
    dt = plant.model.opt.timestep
    tau_max = np.asarray(arm.cfg["limits"]["tau_max"], float)
    q_home = np.array(arm.cfg["postures"]["home"], float)
    ok_all = True

    # ---- 1. error dynamics ----------------------------------------------
    # Start 0.2 rad away from a held posture. If the linearisation is real,
    # the error must decay exactly like a critically damped 2nd-order system:
    #     e(t) = e0 (1 + wn t) exp(-wn t)
    wn, zeta = 12.0, 1.0
    traj = hold_traj(q_home, 1.2, dt)
    e0 = 0.20
    c = ctl.ComputedTorque(arm, wn=wn, zeta=zeta)
    log = ctl.run(plant, arm, c, traj, tau_max=tau_max, q0=q_home - e0)
    a = log.arrays()
    err = (a["q_des"] - a["q"])[:, 2]          # elbow
    t = a["t"]
    pred = e0 * (1.0 + wn * t) * np.exp(-wn * t)
    # compare over the decaying region only
    m = t < 0.8
    rel = np.abs(err[m] - pred[m]).max() / e0
    print(f"1. error dynamics      wn={wn} zeta={zeta}  "
          f"max |measured - predicted| = {rel * 100:.2f} % of e0")
    ok_all &= rel < 0.05

    # ---- 2. pole placement ----------------------------------------------
    print("2. pole placement")
    rows = []
    for wn_i in (6.0, 12.0, 24.0):
        c = ctl.ComputedTorque(arm, wn=wn_i, zeta=1.0)
        lg = ctl.run(plant, arm, c, hold_traj(q_home, 2.0, dt),
                     tau_max=tau_max, q0=q_home - e0)
        aa = lg.arrays()
        e = np.abs((aa["q_des"] - aa["q"])[:, 2])
        # settling: last time the error exceeds 2 % of e0
        idx = np.where(e > 0.02 * e0)[0]
        ts = aa["t"][idx[-1]] if len(idx) else 0.0
        theory = 5.8 / wn_i          # 2% settling, critically damped
        rows.append((wn_i, ts, theory))
        print(f"   wn={wn_i:<5.0f} settling {ts:.3f} s   theory {theory:.3f} s   "
              f"ratio {ts / theory:.2f}")
    ok_all &= all(0.75 < r[1] / r[2] < 1.35 for r in rows)

    # ---- 3. decoupling ---------------------------------------------------
    # Perturb ONE joint. With exact linearisation the others should barely
    # move, even though M(q) is dense and strongly couples them.
    c = ctl.ComputedTorque(arm, wn=12.0, zeta=1.0)
    q_pert = q_home.copy(); q_pert[2] -= 0.25
    log = ctl.run(plant, arm, c, hold_traj(q_home, 1.0, dt),
                  tau_max=tau_max, q0=q_pert)
    a = log.arrays()
    e = np.abs(a["q_des"] - a["q"])
    cross = np.delete(e.max(axis=0), 2).max()
    print(f"3. decoupling          perturbed joint 2 by 0.25 rad; "
          f"worst other joint moved {cross:.2e} rad")
    ok_all &= cross < 2e-3

    # ---- 4. ranking on a real trajectory --------------------------------
    qf = q_home + np.array([0.6, -0.4, 0.5, 0.3, -0.5, 0.8])
    track = tj.quintic(q_home, qf, 2.0, dt)
    ctrls = [
        ctl.JointPID(kp=400.0, kd=40.0, ki=10.0, nq=arm.nq),
        ctl.PDGravity(arm, kp=400.0, kd=40.0),
        ctl.ComputedTorque(arm, wn=20.0, zeta=1.0),
    ]
    print("4. tracking a 2 s quintic")
    print(f"   {'controller':<18}{'joint RMSE':>12}{'EE RMSE':>11}"
          f"{'final EE':>11}{'peak tau':>10}{'effort':>10}")
    results = {}
    for c in ctrls:
        lg = ctl.run(plant, arm, c, track, tau_max=tau_max, settle=0.5)
        mt = ctl.metrics(lg, arm, tau_max)
        results[c.name] = mt
        print(f"   {c.name:<18}{mt['rmse_joint']:>12.2e}{mt['rmse_ee']:>11.2e}"
              f"{mt['final_ee_err']:>11.2e}{mt['peak_tau']:>10.1f}"
              f"{mt['effort']:>10.0f}")
    ok_all &= (results["computed torque"]["rmse_ee"]
               < results["PD+gravity"]["rmse_ee"]
               < results["PID"]["rmse_ee"])

    # ---- 5. saturation is reported --------------------------------------
    # Sweep durations rather than guessing one. A 0.3 s move does NOT saturate
    # (we measured ~85 N.m against a 150 N.m limit); assuming it did made this
    # test assert something untrue.
    print("5. saturation breaks the linearisation")
    print(f"   {'T [s]':>7}{'clipped':>10}{'EE RMSE [m]':>14}{'peak tau':>10}")
    sat_seen = False
    for T in (0.40, 0.25, 0.15, 0.10):
        c = ctl.ComputedTorque(arm, wn=20.0, zeta=1.0)
        lg = ctl.run(plant, arm, c, tj.quintic(q_home, qf, T, dt),
                     tau_max=tau_max, settle=0.4)
        mt = ctl.metrics(lg, arm, tau_max)
        sat_seen |= mt["saturated_frac"] > 0.0
        print(f"   {T:>7.2f}{mt['saturated_frac'] * 100:>9.1f}%"
              f"{mt['rmse_ee']:>14.2e}{mt['peak_tau']:>10.1f}")
    print("   once tau clips, the plant stops receiving the torque the")
    print("   cancellation assumed, and the error dynamics no longer hold.")
    ok_all &= sat_seen

    print("\nPASS" if ok_all else "\nFAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
