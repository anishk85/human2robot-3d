"""
Validate trajectory generation.

  1. boundary conditions   does it start/end where and how it should
  2. differential consistency   is dq really d(q)/dt, ddq really d(dq)/dt
  3. smoothness class      quintic C2 at the ends, cubic only C1 (by design)
  4. trapezoidal optimality   respects limits, synchronised, faster than quintic
  5. spline                passes through waypoints
  6. cartesian             the resulting q(t) actually traces the path in MuJoCo
  7. time scaling          dq ~ 1/s, ddq ~ 1/s^2
  8. limit checking        detects a trajectory that violates torque limits

    python tests/test_trajectory.py
"""
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import plant as plant_mod
from src import robot_model as rm
from src import trajectory as tj

DT = 1e-3


def fd_consistency(traj) -> tuple[float, float]:
    """Compare stored dq/ddq against finite differences of q/dq. Interior only."""
    t = traj.t
    dq_fd = np.gradient(traj.q, t, axis=0)
    ddq_fd = np.gradient(traj.dq, t, axis=0)
    s = slice(2, -2)
    return (float(np.abs(dq_fd[s] - traj.dq[s]).max()),
            float(np.abs(ddq_fd[s] - traj.ddq[s]).max()))


def main() -> int:
    arm = rm.load("ur5e")
    plant = plant_mod.load("ur5e")
    ok_all = True

    q0 = np.array(arm.cfg["postures"]["home"], float)
    qf = q0 + np.array([0.6, -0.4, 0.5, 0.3, -0.5, 0.8])

    # ---- 1. boundary conditions -----------------------------------------
    quin = tj.quintic(q0, qf, 3.0, DT)
    bc = max(
        np.abs(quin.q[0] - q0).max(), np.abs(quin.q[-1] - qf).max(),
        np.abs(quin.dq[0]).max(), np.abs(quin.dq[-1]).max(),
        np.abs(quin.ddq[0]).max(), np.abs(quin.ddq[-1]).max(),
    )
    print(f"1. quintic boundaries       max violation {bc:.2e}  "
          f"(q0,qf,dq=0,ddq=0 at both ends)")
    ok_all &= bc < 1e-10

    # ---- 2. differential consistency ------------------------------------
    for traj in (quin, tj.cubic(q0, qf, 3.0, DT)):
        e_dq, e_ddq = fd_consistency(traj)
        print(f"2. {traj.name:<12} d/dt check   dq {e_dq:.2e}   ddq {e_ddq:.2e}")
        ok_all &= e_dq < 1e-6 and e_ddq < 1e-3

    # ---- 3. smoothness class --------------------------------------------
    cub = tj.cubic(q0, qf, 3.0, DT)
    print(f"3. endpoint |ddq|           quintic {np.abs(quin.ddq[0]).max():.3f}"
          f"   cubic {np.abs(cub.ddq[0]).max():.3f}  (cubic steps, by design)")
    ok_all &= np.abs(quin.ddq[0]).max() < 1e-9 and np.abs(cub.ddq[0]).max() > 0.1

    # ---- 4. trapezoidal --------------------------------------------------
    dq_lim = np.asarray(arm.cfg["limits"]["dq_max"], float)
    ddq_lim = np.full(arm.nq, 4.0)
    trap = tj.trapezoidal(q0, qf, dq_lim, ddq_lim, DT)
    v_ok = np.abs(trap.dq).max() <= dq_lim.max() * 1.01
    a_ok = np.abs(trap.ddq).max() <= ddq_lim.max() * 1.01
    end_ok = np.abs(trap.q[-1] - qf).max()
    # synchronised: every moving joint stops at the same time
    moving = np.abs(qf - q0) > 1e-6
    last_motion = [np.max(np.where(np.abs(trap.dq[:, j]) > 1e-6)[0])
                   for j in range(arm.nq) if moving[j]]
    sync = max(last_motion) - min(last_motion)
    print(f"4. trapezoidal              T={trap.duration:.2f}s  "
          f"vel_ok={v_ok}  acc_ok={a_ok}  endpoint {end_ok:.2e}  "
          f"sync spread {sync} samples")
    ok_all &= v_ok and a_ok and end_ok < 1e-6 and sync < 5

    # Peak-velocity comparison at equal duration. Quintic peaks at 1.875*D/T.
    # A trapezoid that CRUISES peaks lower; a triangular one (never reaching
    # cruise speed, as here, because ddq_max binds) peaks at 2*D/T — higher.
    quin_same = tj.quintic(q0, qf, trap.duration, DT)
    cruised = np.sum(np.abs(np.abs(trap.dq).max(axis=0) - dq_lim) < 1e-6) > 0
    print(f"   equal duration ({trap.duration:.2f}s): quintic peak |dq| "
          f"{np.abs(quin_same.dq).max():.3f}  vs trapezoidal "
          f"{np.abs(trap.dq).max():.3f}   trapezoid cruises: {cruised}")

    # ---- 5. spline through waypoints -------------------------------------
    W = np.array([q0, q0 + 0.3, q0 - 0.2, qf])
    sp = tj.spline(W, dt=DT)
    worst = 0.0
    for w in W:
        d = np.linalg.norm(sp.q - w, axis=1).min()
        worst = max(worst, d)
    print(f"5. spline waypoints         worst miss {worst:.2e}  "
          f"T={sp.duration:.2f}s")
    ok_all &= worst < 1e-3

    # ---- 6. cartesian path lands on the path in MuJoCo -------------------
    R = rm.forward_kinematics(arm, q0).rotation
    p0 = rm.forward_kinematics(arm, q0).translation
    pf = p0 + np.array([0.15, 0.10, -0.05])
    lin, info = tj.line(arm, p0, pf, R, 3.0, DT, q_init=q0)
    errs = []
    for k in range(0, len(lin.t), 50):
        a = lin.t[k] / lin.duration
        s = 10 * a ** 3 - 15 * a ** 4 + 6 * a ** 5
        want = p0 + s * (pf - p0)
        plant.set_state(lin.q[k])
        got, _ = plant.site_pose(arm.cfg["ee_frame"])
        errs.append(np.linalg.norm(got - want))
    print(f"6. cartesian line           ik_failures={info['ik_failures']}  "
          f"median {info['median_iters']} iters  "
          f"max path error {max(errs):.2e} m")
    ok_all &= info["ik_failures"] == 0 and max(errs) < 2e-3

    # ---- 7. time scaling --------------------------------------------------
    slow = tj.time_scale(quin, 2.0)
    r_v = np.abs(slow.dq).max() / np.abs(quin.dq).max()
    r_a = np.abs(slow.ddq).max() / np.abs(quin.ddq).max()
    print(f"7. time scale x2            dq ratio {r_v:.3f} (want 0.5)   "
          f"ddq ratio {r_a:.3f} (want 0.25)")
    ok_all &= abs(r_v - 0.5) < 1e-9 and abs(r_a - 0.25) < 1e-9

    # ---- 8. torque scales as 1/T^2, and the checker finds the boundary ---
    # Inertial torque ~ M*ddq, and ddq ~ D/T^2, so halving the duration should
    # roughly quadruple the dynamic part of the torque. Sweep T and locate the
    # fastest feasible move — that boundary is the useful output, not a
    # hand-picked "too fast" number.
    print("8. torque vs duration")
    rows, feasible_T = [], None
    for T in (3.0, 1.5, 0.75, 0.5, 0.35, 0.25, 0.15, 0.1):
        c = tj.check_limits(tj.quintic(q0, qf, T, DT), arm)
        rows.append((T, c["peak_tau"], c["tau_violations"]))
        if c["tau_violations"] == 0:
            feasible_T = T
    for T, pk, v in rows:
        flag = "ok" if v == 0 else f"VIOLATES ({v} samples)"
        print(f"   T={T:<5.2f}s  peak_tau={pk:7.1f} N·m   {flag}")
    print(f"   fastest feasible quintic: {feasible_T:.2f}s")

    # quadratic scaling: tau(T/2) - g should be ~4x tau(T) - g
    g_only = tj.check_limits(tj.quintic(q0, qf, 1e4, DT), arm)["peak_tau"]
    t1 = next(pk for T, pk, _ in rows if T == 1.5) - g_only
    t2 = next(pk for T, pk, _ in rows if T == 0.75) - g_only
    print(f"   halving T scales dynamic torque by {t2 / t1:.2f}x (expect ~4)")
    ok_all &= rows[0][2] == 0 and rows[-1][2] > 0 and 3.0 < t2 / t1 < 5.0

    # ---- 9. septic: zero jerk at the endpoints --------------------------
    sep = tj.septic(q0, qf, 3.0, DT)
    jerk_q = np.abs(np.gradient(quin.ddq, quin.t, axis=0))
    jerk_s = np.abs(np.gradient(sep.ddq, sep.t, axis=0))
    bc_s = max(np.abs(sep.q[0] - q0).max(), np.abs(sep.q[-1] - qf).max(),
               np.abs(sep.dq[0]).max(), np.abs(sep.ddq[0]).max())
    print(f"9. septic  boundaries {bc_s:.2e}   endpoint jerk: "
          f"quintic {jerk_q[0].max():.3f} -> septic {jerk_s[0].max():.3f}")
    e_dq, e_ddq = fd_consistency(sep)
    print(f"   d/dt check  dq {e_dq:.2e}  ddq {e_ddq:.2e}   "
          f"peak dq {np.abs(sep.dq).max():.3f} vs quintic "
          f"{np.abs(quin.dq).max():.3f} (smoothness costs speed)")
    ok_all &= (bc_s < 1e-10 and jerk_s[0].max() < 0.05 * jerk_q[0].max()
               and e_dq < 1e-6)

    # ---- 10. jerk_limited respects all three limits ---------------------
    jl = tj.jerk_limited(q0, qf, dq_lim, ddq_lim, 30.0, DT)
    jerk_jl = float(np.abs(np.gradient(jl.ddq, jl.t, axis=0)).max())
    jerk_tr = float(np.abs(np.gradient(trap.ddq, trap.t, axis=0)).max())
    end_jl = np.abs(jl.q[-1] - qf).max()
    print(f"10. jerk_limited  T={jl.duration:.2f}s (trapezoidal {trap.duration:.2f}s)"
          f"  endpoint {end_jl:.2e}")
    print(f"    peak jerk {jerk_jl:.1f} vs trapezoidal {jerk_tr:.1f}  "
          f"-> {jerk_tr / jerk_jl:.0f}x smoother, {jl.duration / trap.duration:.2f}x slower")
    ok_all &= (end_jl < 1e-6 and jerk_jl <= 30.0 * 1.05
               and jl.duration >= trap.duration)

    print("\nPASS" if ok_all else "\nFAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
