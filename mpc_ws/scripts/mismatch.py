"""
Does MPC handle model mismatch?

The common claim is "MPC accounts for the system dynamics, so it is robust to
payload and disturbances". That is only half true, and the half that is false
matters.

MPC predicts using ITS model. An unmodelled 2 kg payload makes those
predictions wrong by exactly as much as it makes computed torque's
feedforward wrong. Both degrade, for the same reason, by about the same
amount. Using a dynamics model is not the same as using the RIGHT one.

What actually closes the gap is estimating the mismatch online and feeding it
back into the prediction — offset-free MPC:

    ddq_measured  from the plant
    ddq_model     = aba(q, dq, tau + d_hat)
    d_hat        += gain * M(q) (ddq_measured - ddq_model)

The optimiser is unchanged. It is simply told the truth about what the arm is
doing. This script measures all three.

    python scripts/mismatch.py
    python scripts/mismatch.py --cases payload friction

Writes data/mismatch.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import control as ctl  # noqa: E402
from src import mpc as M  # noqa: E402
from src import plant as pm  # noqa: E402
from src import robot_model as rm  # noqa: E402
from src import trajectory as tj  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "data"

CASES = {
    "exact": ({}, "no mismatch — the control case"),
    "payload": (dict(payload=2.0), "unmodelled 2 kg at the flange"),
    "payload5": (dict(payload=5.0), "unmodelled 5 kg at the flange"),
    "friction": (dict(friction=2.0), "unmodelled Coulomb friction"),
    "inertia": (dict(inertia_error=0.25), "link masses off by +/-25 %"),
    "all": (dict(payload=2.0, friction=2.0, inertia_error=0.25), "everything"),
}


def run_mpc(plant, arm, traj, c, tau_max, settle=0.5):
    dt = plant.model.opt.timestep
    plant.set_state(traj.q[0], traj.dq[0])
    c.reset()
    log = ctl.ControlLog()
    n = int(round((traj.duration + settle) / dt))
    tau = np.zeros(arm.nq)
    nxt = 0.0
    t_last = 0.0
    for k in range(n + 1):
        t = k * dt
        q, dq = plant.q, plant.dq
        if t >= nxt - 1e-12:
            # Observer first: tell the model what actually happened, then plan.
            c.update_disturbance(q, dq, tau, t - t_last)
            t_last = t
            ref = M.reference_window(traj, t, c.cfg.horizon, c.cfg.dt, arm.nq)
            tau = c(np.concatenate([q, dq]), ref, tau)
            nxt += c.cfg.dt
        tc = np.clip(tau, -tau_max, tau_max)
        qd, _, _ = traj.at(t)
        log.t.append(t); log.q.append(q); log.dq.append(dq); log.q_des.append(qd)
        log.tau.append(tc); log.tau_unclipped.append(tau)
        plant.step(tc)
    return log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=list(CASES))
    ap.add_argument("--duration", type=float, default=2.0)
    args = ap.parse_args()

    arm = rm.load("ur5e")
    tau_max = np.asarray(arm.cfg["limits"]["tau_max"], float)
    q0 = np.array(arm.cfg["postures"]["home"], float)
    qf = q0 + np.array([0.6, -0.4, 0.5, 0.3, -0.5, 0.8])

    base_cfg = dict(horizon=20, dt=0.02, max_iter=12)
    mpc_plain = M.NMPC(arm, M.MPCConfig(**base_cfg), tau_max=tau_max)
    mpc_off = M.NMPC(arm, M.MPCConfig(**base_cfg, offset_free=True),
                     tau_max=tau_max)

    print("EE RMSE [m] — same trajectory, same model, different plant\n")
    print(f"{'plant':<12}{'comp. torque':>14}{'MPC':>12}"
          f"{'MPC offset-free':>18}{'  gain':>8}")
    rows = []
    for name in args.cases:
        kw, note = CASES[name]
        plant = pm.load("ur5e", **kw)
        dt = plant.model.opt.timestep
        traj = tj.quintic(q0, qf, args.duration, dt)

        lg = ctl.run(plant, arm, ctl.ComputedTorque(arm, 20., 1.), traj,
                     tau_max=tau_max, settle=0.5)
        e_ct = ctl.metrics(lg, arm, tau_max)["rmse_ee"]

        lg = run_mpc(plant, arm, traj, mpc_plain, tau_max)
        e_mpc = ctl.metrics(lg, arm, tau_max)["rmse_ee"]

        lg = run_mpc(plant, arm, traj, mpc_off, tau_max)
        e_off = ctl.metrics(lg, arm, tau_max)["rmse_ee"]
        d_final = np.abs(mpc_off._d_hat).max()

        gain = e_mpc / e_off if e_off > 0 else float("inf")
        rows.append(dict(case=name, note=note, ct=e_ct, mpc=e_mpc,
                         mpc_offset_free=e_off, d_hat_max=d_final))
        print(f"{name:<12}{e_ct:>14.2e}{e_mpc:>12.2e}{e_off:>18.2e}"
              f"{gain:>8.1f}x")

    print("\nestimated disturbance at the end of the run (max |d_hat|):")
    for r in rows:
        print(f"   {r['case']:<12}{r['d_hat_max']:>8.2f} N.m   {r['note']}")

    OUT.mkdir(exist_ok=True)
    import csv
    with (OUT / "mismatch.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {OUT / 'mismatch.csv'}")


if __name__ == "__main__":
    main()
