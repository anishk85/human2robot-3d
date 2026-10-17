"""
Benchmark our trajectory generators against reference implementations.

  quintic      vs  roboticstoolbox  rtb.jtraj   (Peter Corke, textbook quintic)
  spline       vs  scipy            CubicSpline (we wrap it; check the wrapper)
  trapezoidal  vs  ruckig                       (state-of-the-art time-optimal,
                                                 jerk-limited, used in industry)

What "agreement" means differs per method:

  quintic      must match rtb to machine precision — it is the same closed
               form, so any difference is a bug in one of us.

  trapezoidal  must NOT match ruckig: ruckig bounds jerk as well as
               acceleration, so it is necessarily slower for the same accel
               limit. The right check is that ours is faster (fewer
               constraints) and that ruckig is smoother (bounded jerk). If
               ours were slower than ruckig, ours would be wrong.

    python tests/compare_trajectory.py
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import robot_model as rm
from src import trajectory as tj

DT = 1e-3


def jerk(traj) -> float:
    """Peak |d(ddq)/dt|. The number that separates C2 from C3."""
    return float(np.abs(np.gradient(traj.ddq, traj.t, axis=0)).max())


def main() -> int:
    arm = rm.load("ur5e")
    q0 = np.array(arm.cfg["postures"]["home"], float)
    qf = q0 + np.array([0.6, -0.4, 0.5, 0.3, -0.5, 0.8])
    T = 2.0
    ok_all = True

    # ================= 1. quintic vs roboticstoolbox =====================
    print("1. QUINTIC  vs  roboticstoolbox rtb.jtraj")
    import roboticstoolbox as rtb

    n = int(round(T / DT)) + 1
    ours = tj.quintic(q0, qf, T, DT)
    t_rtb = np.linspace(0, T, n)
    ref = rtb.jtraj(q0, qf, t_rtb)

    e_q = np.abs(ours.q[:n] - ref.q).max()
    e_dq = np.abs(ours.dq[:n] - ref.qd).max()
    e_ddq = np.abs(ours.ddq[:n] - ref.qdd).max()
    print(f"   max |q - q_rtb|     {e_q:.3e}")
    print(f"   max |dq - qd_rtb|   {e_dq:.3e}")
    print(f"   max |ddq - qdd_rtb| {e_ddq:.3e}")
    same = e_q < 1e-12 and e_dq < 1e-12 and e_ddq < 1e-10
    print(f"   -> {'identical closed form' if same else 'MISMATCH'}")
    ok_all &= same

    # ================= 2. spline vs scipy ================================
    print("\n2. SPLINE  vs  scipy CubicSpline")
    from scipy.interpolate import CubicSpline
    W = np.array([q0, q0 + 0.3, q0 - 0.2, qf])
    sp = tj.spline(W, dt=DT)
    times = np.linspace(0, sp.duration, len(W))
    cs = CubicSpline(times, W, axis=0, bc_type="clamped")
    # our spline reparameterises by distance, so compare at waypoints only
    miss_ours = max(np.linalg.norm(sp.q - w, axis=1).min() for w in W)
    miss_scipy = max(np.linalg.norm(cs(np.linspace(0, sp.duration, 4000)) - w, axis=1).min()
                     for w in W)
    print(f"   worst waypoint miss   ours {miss_ours:.2e}   scipy {miss_scipy:.2e}")
    print(f"   endpoint velocity     ours {np.abs(sp.dq[0]).max():.2e} / "
          f"{np.abs(sp.dq[-1]).max():.2e}   (clamped, want 0)")
    ok_all &= miss_ours < 1e-3 and np.abs(sp.dq[0]).max() < 1e-9

    # ================= 3. trapezoidal vs ruckig ==========================
    print("\n3. TRAPEZOIDAL  vs  ruckig (jerk-limited, time-optimal)")
    from ruckig import InputParameter, OutputParameter, Result, Ruckig

    dq_lim = np.asarray(arm.cfg["limits"]["dq_max"], float)
    ddq_lim = np.full(arm.nq, 3.0)
    jerk_lim = np.full(arm.nq, 30.0)

    t0 = time.perf_counter()
    trap = tj.trapezoidal(q0, qf, dq_lim, ddq_lim, DT)
    ms_ours = 1000 * (time.perf_counter() - t0)

    otg = Ruckig(arm.nq, DT)
    inp = InputParameter(arm.nq)
    inp.current_position = q0.tolist()
    inp.current_velocity = [0.0] * arm.nq
    inp.current_acceleration = [0.0] * arm.nq
    inp.target_position = qf.tolist()
    inp.target_velocity = [0.0] * arm.nq
    inp.target_acceleration = [0.0] * arm.nq
    inp.max_velocity = dq_lim.tolist()
    inp.max_acceleration = ddq_lim.tolist()
    inp.max_jerk = jerk_lim.tolist()

    out = OutputParameter(arm.nq)
    t0 = time.perf_counter()
    qs, dqs, ddqs, ts = [], [], [], []
    res = Result.Working
    k = 0
    while res == Result.Working and k < 200000:
        res = otg.update(inp, out)
        qs.append(list(out.new_position))
        dqs.append(list(out.new_velocity))
        ddqs.append(list(out.new_acceleration))
        ts.append(out.time)
        out.pass_to_input(inp)
        k += 1
    ms_ruckig = 1000 * (time.perf_counter() - t0)
    ruck = tj.Trajectory(np.array(ts), np.array(qs), np.array(dqs),
                         np.array(ddqs), "ruckig")

    c_ours = tj.check_limits(trap, arm)
    c_ruck = tj.check_limits(ruck, arm)

    print(f"   {'':<14}{'T [s]':>8}{'peak dq':>10}{'peak ddq':>10}"
          f"{'peak jerk':>11}{'peak tau':>10}{'gen ms':>9}")
    for label, tr, c, ms in (("ours", trap, c_ours, ms_ours),
                             ("ruckig", ruck, c_ruck, ms_ruckig)):
        print(f"   {label:<14}{tr.duration:>8.3f}{c['peak_dq']:>10.3f}"
              f"{c['peak_ddq']:>10.3f}{jerk(tr):>11.1f}{c['peak_tau']:>10.1f}"
              f"{ms:>9.1f}")

    end_err = np.abs(ruck.q[-1] - qf).max()
    faster = trap.duration <= ruck.duration + 1e-9
    smoother = jerk(ruck) < jerk(trap)
    print(f"   ruckig endpoint error {end_err:.2e}")
    print(f"   ours faster (no jerk limit): {faster}   "
          f"ruckig smoother (bounded jerk): {smoother}")
    print("   -> expected: ours shorter in time, ruckig far lower jerk")
    ok_all &= faster and smoother and end_err < 1e-6

    # both must respect the limits they were given
    v_ok = c_ours["peak_dq"] <= dq_lim.max() * 1.01
    a_ok = c_ours["peak_ddq"] <= ddq_lim.max() * 1.01
    print(f"   ours respects its own limits: vel {v_ok}  acc {a_ok}")
    ok_all &= v_ok and a_ok

    print("\nPASS" if ok_all else "\nFAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
