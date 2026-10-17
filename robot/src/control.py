"""
Tracking controllers — making the arm follow q_d(t).

Three, in increasing order of how much they know about the robot:

    JointPID      knows nothing. Per-joint error feedback.
    PDGravity     knows g(q). Cancels the one term that acts at rest.
    ComputedTorque knows M, C and g. Cancels all of them.

THE IDEA BEHIND COMPUTED TORQUE
The arm obeys

    M(q) qdd + C(q,qd) qd + g(q) = tau

Choose

    qdd_cmd = qdd_d + Kd e_dot + Kp e,        e = q_d - q
    tau     = M(q) qdd_cmd + C(q,qd) qd + g(q)

Substitute the second into the first. If the model is exact, M, C and g cancel
on both sides and what remains is

    qdd = qdd_cmd   =>   e_ddot + Kd e_dot + Kp e = 0

A linear, constant-coefficient, DECOUPLED second-order system — one per joint,
with no inertia terms and no cross-coupling left. The nonlinear 6-DoF robot has
become six independent spring-dampers. That is feedback linearisation, and it
is why gains can be chosen by pole placement:

    Kp = wn^2,   Kd = 2 zeta wn

You pick a settling time and a damping ratio; the robot obeys. No tuning by
trial, no gain scheduling by configuration.

THE CATCH, WHICH IS THE WHOLE PROJECT
The cancellation is exact only if the model is exact. With M_hat != M the
leftover terms re-enter as a disturbance that depends on acceleration, and the
error dynamics stop being linear or decoupled. Everything we do after this is
about what to do when that happens.
"""
from dataclasses import dataclass, field

import numpy as np

from src import robot_model as rm
from src.robot_model import ArmModel


@dataclass
class ControlLog:
    t: list = field(default_factory=list)
    q: list = field(default_factory=list)
    dq: list = field(default_factory=list)
    q_des: list = field(default_factory=list)
    tau: list = field(default_factory=list)
    tau_unclipped: list = field(default_factory=list)

    def arrays(self) -> dict:
        return {k: np.asarray(v) for k, v in self.__dict__.items()}


class Controller:
    name = "base"

    def reset(self) -> None:
        pass

    def tau(self, q, dq, q_d, dq_d, ddq_d, dt) -> np.ndarray:
        raise NotImplementedError


class JointPID(Controller):
    """
    Per-joint PID. Knows nothing about the robot.

    Each joint is treated as an independent system, which it is not: M(q) is
    dense, so accelerating the elbow applies torque at the shoulder. The PID
    sees that as an unexplained disturbance and reacts after the fact.
    """
    name = "PID"

    def __init__(self, kp, kd, ki=None, nq: int = 6):
        self.kp = np.broadcast_to(np.asarray(kp, float), (nq,)).copy()
        self.kd = np.broadcast_to(np.asarray(kd, float), (nq,)).copy()
        self.ki = (np.zeros(nq) if ki is None
                   else np.broadcast_to(np.asarray(ki, float), (nq,)).copy())
        self._int = np.zeros(nq)

    def reset(self) -> None:
        self._int[:] = 0.0

    def tau(self, q, dq, q_d, dq_d, ddq_d, dt):
        e, de = q_d - q, dq_d - dq
        self._int += e * dt
        return self.kp * e + self.kd * de + self.ki * self._int


class PDGravity(Controller):
    """
    PD plus gravity compensation.

    g(q) is the term that acts even at rest, so cancelling it removes the
    steady-state droop that otherwise forces large integral gains. Still blind
    to inertia and Coriolis, so it degrades as the arm moves faster.
    """
    name = "PD+gravity"

    def __init__(self, arm: ArmModel, kp, kd):
        self.arm = arm
        self.kp = np.broadcast_to(np.asarray(kp, float), (arm.nq,)).copy()
        self.kd = np.broadcast_to(np.asarray(kd, float), (arm.nq,)).copy()

    def tau(self, q, dq, q_d, dq_d, ddq_d, dt):
        e, de = q_d - q, dq_d - dq
        return self.kp * e + self.kd * de + rm.gravity_torque(self.arm, q)


class ComputedTorque(Controller):
    """
    Full inverse-dynamics feedback linearisation.

    Gains are specified as (wn, zeta) rather than (Kp, Kd), because after
    linearisation those ARE the closed-loop natural frequency and damping
    ratio of every joint. zeta=1 is critical damping: fastest approach with no
    overshoot. Settling time is roughly 4.6/(zeta*wn).
    """
    name = "computed torque"

    def __init__(self, arm: ArmModel, wn: float = 20.0, zeta: float = 1.0,
                 model: ArmModel | None = None):
        self.arm = arm                 # the plant we are controlling
        self.model = model or arm      # the model we BELIEVE (may differ)
        self.wn, self.zeta = wn, zeta
        self.kp = np.full(arm.nq, wn ** 2)
        self.kd = np.full(arm.nq, 2.0 * zeta * wn)

    def tau(self, q, dq, q_d, dq_d, ddq_d, dt):
        e, de = q_d - q, dq_d - dq
        ddq_cmd = ddq_d + self.kd * de + self.kp * e
        return rm.inverse_dynamics(self.model, q, dq, ddq_cmd)


def run(plant, arm: ArmModel, ctrl: Controller, traj, tau_max=None,
        q0=None, settle: float = 0.0) -> ControlLog:
    """
    Close the loop: controller (Pinocchio) -> plant (MuJoCo) -> back.

    Torque saturation is applied and BOTH values logged. That matters: once
    tau saturates, feedback linearisation silently stops holding — the plant
    no longer receives the torque the cancellation assumed — and tracking
    degrades in a way the error dynamics cannot explain. Logging only the
    clipped value hides the cause.
    """
    ctrl.reset()
    dt = plant.model.opt.timestep
    q_start = traj.q[0] if q0 is None else np.asarray(q0, float)
    plant.set_state(q_start, traj.dq[0] if q0 is None else None)
    tau_max = None if tau_max is None else np.asarray(tau_max, float)

    log = ControlLog()
    n = int(round((traj.duration + settle) / dt))
    for k in range(n + 1):
        t = k * dt
        q, dq = plant.q, plant.dq
        q_d, dq_d, ddq_d = traj.at(t)

        tau = ctrl.tau(q, dq, q_d, dq_d, ddq_d, dt)
        tau_c = tau if tau_max is None else np.clip(tau, -tau_max, tau_max)

        log.t.append(t); log.q.append(q); log.dq.append(dq)
        log.q_des.append(q_d); log.tau.append(tau_c); log.tau_unclipped.append(tau)

        plant.step(tau_c)
    return log


def metrics(log: ControlLog, arm: ArmModel, tau_max=None) -> dict:
    """The numbers every controller is scored on. Same set for all of them."""
    a = log.arrays()
    err = a["q_des"] - a["q"]
    dt = float(a["t"][1] - a["t"][0])

    ee_err = []
    for k in range(0, len(a["t"]), 5):
        p = rm.forward_kinematics(arm, a["q"][k]).translation
        p_d = rm.forward_kinematics(arm, a["q_des"][k]).translation
        ee_err.append(np.linalg.norm(p - p_d))
    ee_err = np.asarray(ee_err)

    # Settling time to the FINAL target, which is the honest metric when the
    # reference itself is dynamically infeasible. Tracking RMSE against an
    # impossible reference rewards the controller that chases it hardest and
    # punishes the one that correctly plans around the torque limit — which is
    # exactly backwards.
    target = a["q_des"][-1]
    tol = 1e-3                       # metres at the end-effector
    settle_t = float("nan")
    reach = []
    for k in range(0, len(a["t"]), 5):
        p_k = rm.forward_kinematics(arm, a["q"][k]).translation
        p_t = rm.forward_kinematics(arm, target).translation
        reach.append((a["t"][k], np.linalg.norm(p_k - p_t)))
    for i in range(len(reach) - 1, -1, -1):
        if reach[i][1] > tol:
            settle_t = reach[min(i + 1, len(reach) - 1)][0]
            break
    else:
        settle_t = 0.0

    out = {
        "settling_s": settle_t,
        "rmse_joint": float(np.sqrt(np.mean(err ** 2))),
        "max_joint_err": float(np.abs(err).max()),
        "final_joint_err": float(np.abs(err[-1]).max()),
        "rmse_ee": float(np.sqrt(np.mean(ee_err ** 2))),
        "max_ee_err": float(ee_err.max()),
        "final_ee_err": float(ee_err[-1]),
        "effort": float(np.sum(a["tau"] ** 2) * dt),
        "peak_tau": float(np.abs(a["tau"]).max()),
    }
    if tau_max is not None:
        tm = np.asarray(tau_max, float)
        out["saturated_frac"] = float(
            np.mean(np.abs(a["tau_unclipped"]) > tm[None, :] + 1e-9))
    return out
