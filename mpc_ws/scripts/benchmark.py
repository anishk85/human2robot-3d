"""
The benchmark: every controller, same tasks, same seeds, one table.

    python scripts/benchmark.py --tasks T1 T2 T5
    python scripts/benchmark.py --all

Tasks are chosen to isolate WHERE MPC can win, not to flatter it:

  T1  easy tracking, exact model, slow
      Computed torque should WIN or tie. Reported because a benchmark that
      only shows favourable cases is not evidence. If we cannot reproduce
      "CT is excellent when the model is right", our setup is wrong.

  T2  aggressive reach that REQUIRES saturating torque
      The cleanest MPC win available. CT computes a torque and then clips it,
      which silently breaks the feedback linearisation. MPC has tau_max as a
      constraint and plans a feasible trajectory instead.

  T5  unknown payload
      Both degrade — they share the same wrong model. Reported honestly,
      because this is what motivates residual learning, not MPC.

Writes data/benchmark.csv
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import control as ctl  # noqa: E402
from src import mpc as M  # noqa: E402
from src import plant as pm  # noqa: E402
from src import robot_model as rm  # noqa: E402
from src import trajectory as tj  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "data"

TASKS = {
    # name: (duration, plant kwargs, note)
    "T1": (2.5, {}, "easy tracking, exact model"),
    # 0.45 s was NOT torque-limited: peak 36.6 N.m against a 150 N.m limit,
    # 0 % clipped. A task meant to showcase constraint handling that never
    # touches the constraint tests nothing. 0.15 s demands ~210 N.m, so the
    # limit genuinely binds.
    "T2": (0.15, {}, "aggressive reach, torque-limited"),
    "T5": (2.0, dict(payload=2.0), "unknown 2 kg payload"),
    "T5b": (2.0, dict(friction=2.0), "unmodelled friction"),
    "T5c": (2.0, dict(payload=2.0, friction=2.0, inertia_error=0.20), "all mismatch"),
}


def run_mpc(plant, arm, traj, mpc_ctrl, tau_max, settle=0.3):
    """Closed loop with MPC: solve at mpc_dt, hold tau between solves."""
    dt = plant.model.opt.timestep
    mpc_dt = mpc_ctrl.cfg.dt
    plant.set_state(traj.q[0], traj.dq[0])
    mpc_ctrl.reset()

    log = ctl.ControlLog()
    n = int(round((traj.duration + settle) / dt))
    tau = np.zeros(arm.nq)
    next_solve = 0.0
    for k in range(n + 1):
        t = k * dt
        q, dq = plant.q, plant.dq
        if t >= next_solve - 1e-12:
            ref = M.reference_window(traj, t, mpc_ctrl.cfg.horizon, mpc_dt, arm.nq)
            tau = mpc_ctrl(np.concatenate([q, dq]), ref, tau)
            next_solve += mpc_dt
        tau_c = np.clip(tau, -tau_max, tau_max)
        q_d, dq_d, _ = traj.at(t)
        log.t.append(t); log.q.append(q); log.dq.append(dq)
        log.q_des.append(q_d); log.tau.append(tau_c); log.tau_unclipped.append(tau)
        plant.step(tau_c)
    return log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=["T1", "T2", "T5"])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--mpc-dt", type=float, default=0.02)
    args = ap.parse_args()
    tasks = list(TASKS) if args.all else args.tasks

    arm = rm.load("ur5e")
    tau_max = np.asarray(arm.cfg["limits"]["tau_max"], float)
    q0 = np.array(arm.cfg["postures"]["home"], float)
    qf = q0 + np.array([0.6, -0.4, 0.5, 0.3, -0.5, 0.8])

    print("building MPC (one-off compile) ...", flush=True)
    t0 = time.perf_counter()
    cfg = M.MPCConfig(horizon=args.horizon, dt=args.mpc_dt)
    mpc_ctrl = M.NMPC(arm, cfg, tau_max=tau_max)
    print(f"  {time.perf_counter() - t0:.1f} s\n")

    rows = []
    for name in tasks:
        duration, kw, note = TASKS[name]
        print(f"=== {name}: {note}   (T = {duration} s)")
        plant = pm.load("ur5e", **kw)
        dt = plant.model.opt.timestep
        traj = tj.quintic(q0, qf, duration, dt)

        print(f"   {'controller':<17}{'EE RMSE':>11}{'final EE':>11}"
              f"{'settle s':>10}{'clip %':>9}{'peak tau':>10}{'solve ms':>10}")
        for label, maker in [
            ("PID", lambda: ctl.JointPID(400., 40., 10., arm.nq)),
            ("PD+gravity", lambda: ctl.PDGravity(arm, 400., 40.)),
            ("computed torque", lambda: ctl.ComputedTorque(arm, 20., 1.)),
            ("MPC", None),
        ]:
            if maker is None:
                log = run_mpc(plant, arm, traj, mpc_ctrl, tau_max)
                ms = mpc_ctrl.stats.summary()["mean_ms"]
            else:
                log = ctl.run(plant, arm, maker(), traj, tau_max=tau_max, settle=0.3)
                ms = 0.0
            m = ctl.metrics(log, arm, tau_max)
            rows.append(dict(task=name, note=note, controller=label, **m,
                             solve_ms=ms))
            print(f"   {label:<17}{m['rmse_ee']:>11.2e}{m['final_ee_err']:>11.2e}"
                  f"{m['settling_s']:>10.3f}"
                  f"{100 * m['saturated_frac']:>8.1f}%{m['peak_tau']:>10.1f}"
                  f"{ms:>10.1f}")
        print()

    OUT.mkdir(exist_ok=True)
    import csv
    path = OUT / "benchmark.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
