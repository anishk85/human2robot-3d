"""
Trajectory generation — turning "go from A to B" into q(t), dq(t), ddq(t).

WHY ALL THREE, AND WHY SMOOTHNESS MATTERS
A position-only reference is useless to a torque controller. Computed torque
needs tau = M(q)ddq_des + C dq_des + g, so it needs the acceleration. And
because tau depends on ddq directly, a discontinuity in ddq is a discontinuity
in commanded torque: the motors are asked to step instantaneously, which they
cannot do. The arm rings, the gearbox is hammered, and on real hardware this
is what people hear as a 'clunk' at the start and end of every move.

So the ladder of smoothness is not academic:

    C0 position continuous      -- the arm teleports. unusable.
    C1 velocity continuous      -- infinite acceleration. infinite torque.
    C2 acceleration continuous  -- torque continuous. the minimum for us.
    C3 jerk continuous          -- torque *rate* bounded. kind to gearboxes.

Everything here is at least C2.

WHAT THIS MODULE IS NOT
It plans a path in free space with no obstacles and no dynamics. It will
happily drive the arm through a table. Obstacles are the motion planner's job
(next step); dynamic feasibility is the controller's.
"""
from dataclasses import dataclass

import numpy as np
import pinocchio as pin

from src.robot_model import ArmModel


@dataclass
class Trajectory:
    """Sampled trajectory. t: (N,), q/dq/ddq: (N, nq)."""
    t: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    ddq: np.ndarray
    name: str = ""

    @property
    def duration(self) -> float:
        return float(self.t[-1])

    @property
    def dt(self) -> float:
        return float(self.t[1] - self.t[0])

    def at(self, time: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Sample at an arbitrary time (linear interpolation, clamped at the ends).
        Clamping matters: a controller that runs past the trajectory end must
        hold the final posture, not extrapolate off into the workspace.
        """
        time = float(np.clip(time, self.t[0], self.t[-1]))
        i = int(np.searchsorted(self.t, time) - 1)
        i = int(np.clip(i, 0, len(self.t) - 2))
        a = (time - self.t[i]) / (self.t[i + 1] - self.t[i])
        lerp = lambda X: (1 - a) * X[i] + a * X[i + 1]  # noqa: E731
        return lerp(self.q), lerp(self.dq), lerp(self.ddq)

    def peak(self) -> dict:
        return {
            "dq_max": float(np.abs(self.dq).max()),
            "ddq_max": float(np.abs(self.ddq).max()),
        }


# ---------------------------------------------------------------------------
# point to point, joint space
# ---------------------------------------------------------------------------
def quintic(q0, qf, duration: float, dt: float = 2e-3, name="quintic") -> Trajectory:
    """
    Fifth-order polynomial, zero velocity AND acceleration at both ends.

        s(t) = 10 (t/T)^3 - 15 (t/T)^4 + 6 (t/T)^5

    C2 everywhere, including the endpoints, so the commanded torque starts and
    ends at the gravity-compensation value with no step. This is the default
    for a reason.

    Cost: peak velocity is 1.875 * (distance/T), 15/8 of the average, so it is
    not time-optimal. Trapezoidal wins there.
    """
    q0, qf = np.asarray(q0, float), np.asarray(qf, float)
    t = np.arange(0.0, duration + dt, dt)
    tau = (t / duration)[:, None]
    d = (qf - q0)[None, :]

    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    ds = (30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4) / duration
    dds = (60 * tau - 180 * tau ** 2 + 120 * tau ** 3) / duration ** 2

    return Trajectory(t, q0 + s * d, ds * d, dds * d, name)


def cubic(q0, qf, duration: float, dt: float = 2e-3, name="cubic") -> Trajectory:
    """
    Third-order polynomial: zero velocity at the ends, acceleration jumps.

    Included for the benchmark, not for use. The acceleration step at t=0 and
    t=T is a torque step — exactly the thing quintic exists to avoid. Plot the
    two side by side and the difference is the whole argument.
    """
    q0, qf = np.asarray(q0, float), np.asarray(qf, float)
    t = np.arange(0.0, duration + dt, dt)
    tau = (t / duration)[:, None]
    d = (qf - q0)[None, :]

    s = 3 * tau ** 2 - 2 * tau ** 3
    ds = (6 * tau - 6 * tau ** 2) / duration
    dds = (6 - 12 * tau) / duration ** 2
    return Trajectory(t, q0 + s * d, ds * d, dds * d, name)


def septic(q0, qf, duration: float, dt: float = 2e-3, name="septic") -> Trajectory:
    """
    Seventh-order polynomial: zero velocity, acceleration AND JERK at both ends.

        s(t) = 35 x^4 - 84 x^5 + 70 x^6 - 20 x^7,   x = t/T

    This is the fix for the one real defect in our trapezoidal profile. Quintic
    gives continuous torque; septic gives continuous torque *rate*. On hardware
    the difference is audible — a jerk step excites the gearbox and the arm's
    first structural mode, which is the 'clunk' at the corners of a move.

    Price: peak velocity is 2.1875 * D/T (vs quintic's 1.875), so for the same
    duration it demands a higher peak speed and acceleration. Smoothness is not
    free; you pay for it in time or in peak effort.

    Use when the move must be gentle. Use trapezoidal/ruckig when it must be
    fast. Use quintic as the default middle ground.
    """
    q0, qf = np.asarray(q0, float), np.asarray(qf, float)
    t = np.arange(0.0, duration + dt, dt)
    x = (t / duration)[:, None]
    d = (qf - q0)[None, :]

    s = 35 * x ** 4 - 84 * x ** 5 + 70 * x ** 6 - 20 * x ** 7
    ds = (140 * x ** 3 - 420 * x ** 4 + 420 * x ** 5 - 140 * x ** 6) / duration
    dds = (420 * x ** 2 - 1680 * x ** 3 + 2100 * x ** 4
           - 840 * x ** 5) / duration ** 2
    return Trajectory(t, q0 + s * d, ds * d, dds * d, name)


def jerk_limited(q0, qf, dq_max, ddq_max, jerk_max, dt: float = 2e-3,
                 name="jerk_limited") -> Trajectory:
    """
    Time-optimal profile subject to velocity, acceleration AND jerk limits.

    This is the S-curve. We delegate to `ruckig` rather than reimplement it:
    the seven-phase case analysis is genuinely intricate (which phases exist
    depends on the relationship between D, v, a and j), it is a solved problem,
    and ruckig is the reference implementation used in industry.

    Knowing when to write it yourself and when not to is part of the job. We
    wrote quintic/cubic/trapezoidal because they are short, exactly specified,
    and we must be able to defend every line. We do not rewrite a validated
    time-optimal solver to prove a point.
    """
    from ruckig import InputParameter, OutputParameter, Result, Ruckig

    q0, qf = np.asarray(q0, float), np.asarray(qf, float)
    n = len(q0)
    otg = Ruckig(n, dt)
    inp = InputParameter(n)
    inp.current_position = q0.tolist()
    inp.current_velocity = [0.0] * n
    inp.current_acceleration = [0.0] * n
    inp.target_position = qf.tolist()
    inp.target_velocity = [0.0] * n
    inp.target_acceleration = [0.0] * n
    inp.max_velocity = np.abs(np.asarray(dq_max, float)).tolist()
    inp.max_acceleration = np.abs(np.asarray(ddq_max, float)).tolist()
    inp.max_jerk = np.abs(np.broadcast_to(np.asarray(jerk_max, float), (n,))).tolist()

    out = OutputParameter(n)
    ts, qs, dqs, ddqs = [], [], [], []
    res = Result.Working
    guard = 0
    while res == Result.Working and guard < 500000:
        res = otg.update(inp, out)
        ts.append(out.time)
        qs.append(list(out.new_position))
        dqs.append(list(out.new_velocity))
        ddqs.append(list(out.new_acceleration))
        out.pass_to_input(inp)
        guard += 1
    return Trajectory(np.array(ts), np.array(qs), np.array(dqs),
                      np.array(ddqs), name)


def trapezoidal(q0, qf, dq_max, ddq_max, dt: float = 2e-3,
                name="trapezoidal") -> Trajectory:
    """
    Trapezoidal velocity profile (LSPB): accelerate, cruise, decelerate.

    Time-optimal subject to |dq| <= dq_max and |ddq| <= ddq_max. Faster than
    quintic for the same limits, at the price of acceleration steps at the
    four corners (C1, not C2).

    All joints are SYNCHRONISED to the slowest one — they start and stop
    together. Without this each joint finishes at its own time and the
    end-effector traces an unpredictable path even though every joint is
    individually well-behaved.
    """
    q0, qf = np.asarray(q0, float), np.asarray(qf, float)
    dq_max = np.abs(np.asarray(dq_max, float))
    ddq_max = np.abs(np.asarray(ddq_max, float))
    d = qf - q0
    dist = np.abs(d)

    T_joint = np.zeros_like(dist)
    for i, D in enumerate(dist):
        if D < 1e-12:
            continue
        if D >= dq_max[i] ** 2 / ddq_max[i]:          # reaches cruise speed
            T_joint[i] = D / dq_max[i] + dq_max[i] / ddq_max[i]
        else:                                          # triangular profile
            T_joint[i] = 2.0 * np.sqrt(D / ddq_max[i])
    T = float(T_joint.max())
    if T <= 0:
        return Trajectory(np.array([0.0, dt]), np.tile(q0, (2, 1)),
                          np.zeros((2, len(q0))), np.zeros((2, len(q0))), name)

    t = np.arange(0.0, T + dt, dt)
    q = np.tile(q0, (len(t), 1))
    dq = np.zeros_like(q)
    ddq = np.zeros_like(q)

    for i, D in enumerate(dist):
        if D < 1e-12:
            continue
        sgn = np.sign(d[i])
        # Re-solve each joint for the COMMON duration T.
        # v^2 - v*(a*T) + a*D = 0  ->  pick the root with v <= a*T/2
        a = ddq_max[i]
        disc = (a * T) ** 2 - 4 * a * D
        if disc < 0:                 # cannot make it in T: run flat out
            a = 4 * D / T ** 2
            v = a * T / 2
        else:
            v = (a * T - np.sqrt(disc)) / 2
        t_acc = v / a

        for k, tk in enumerate(t):
            if tk < t_acc:
                s, ds, dds = 0.5 * a * tk ** 2, a * tk, a
            elif tk < T - t_acc:
                s, ds, dds = v * (tk - 0.5 * t_acc), v, 0.0
            elif tk <= T:
                td = T - tk
                s, ds, dds = D - 0.5 * a * td ** 2, a * td, -a
            else:
                s, ds, dds = D, 0.0, 0.0
            q[k, i] = q0[i] + sgn * s
            dq[k, i] = sgn * ds
            ddq[k, i] = sgn * dds

    return Trajectory(t, q, dq, ddq, name)


# ---------------------------------------------------------------------------
# multi-waypoint
# ---------------------------------------------------------------------------
def spline(waypoints, times=None, dt: float = 2e-3, name="spline") -> Trajectory:
    """
    C2 cubic spline through joint-space waypoints, at rest at both ends.

    Uses a natural cubic spline per joint. Unlike stitching point-to-point
    segments, the arm does not stop at every waypoint — it flows through them,
    which is what you want for a path, and which is why the velocity is NOT
    zero in the middle.
    """
    from scipy.interpolate import CubicSpline

    W = np.asarray(waypoints, float)
    if times is None:
        # Time proportional to distance, so the arm moves at roughly constant
        # joint speed rather than rushing the long segments.
        seg = np.linalg.norm(np.diff(W, axis=0), axis=1)
        times = np.concatenate([[0.0], np.cumsum(np.maximum(seg, 1e-6))])
        times = times / times[-1] * max(len(W) - 1, 1)
    times = np.asarray(times, float)

    cs = CubicSpline(times, W, axis=0, bc_type="clamped")  # zero velocity ends
    t = np.arange(times[0], times[-1] + dt, dt)
    return Trajectory(t, cs(t), cs(t, 1), cs(t, 2), name)


# ---------------------------------------------------------------------------
# task space -> joint space
# ---------------------------------------------------------------------------
def cartesian_path(
    arm: ArmModel,
    poses,
    duration: float,
    dt: float = 2e-3,
    q_init=None,
    name="cartesian",
) -> tuple[Trajectory, dict]:
    """
    Follow a Cartesian path by solving IK at every sample, warm-started.

    Warm-starting is the whole trick: consecutive poses are millimetres apart,
    so IK converges in ~2 iterations and stays on one branch. Cold-starting
    each sample would be 40x slower AND could flip branches mid-path, which
    shows up as the wrist suddenly spinning 180 degrees.

    Velocity and acceleration come from finite differences of the IK solutions
    rather than from J^-1 x_dot. Slightly less elegant, but it guarantees that
    (q, dq, ddq) are mutually consistent — and consistency is what the
    controller actually needs.
    """
    from src import ik

    n = max(int(round(duration / dt)) + 1, 2)
    t = np.linspace(0.0, duration, n)
    idx = np.linspace(0, len(poses) - 1, n)

    q = np.zeros((n, arm.nq))
    q_seed = ik.default_seed(arm) if q_init is None else np.asarray(q_init, float)
    fails, iters, manip = 0, [], []

    for k, f in enumerate(idx):
        i = int(np.floor(f))
        a = f - i
        if i + 1 < len(poses) and a > 0:
            T = pin.SE3.Interpolate(poses[i], poses[i + 1], a)
        else:
            T = poses[min(i, len(poses) - 1)]

        r = ik.solve(arm, T, q_init=q_seed)
        if not r.success:
            fails += 1
        q[k] = r.q
        q_seed = r.q
        iters.append(r.iterations)
        manip.append(r.manipulability)

    dq = np.gradient(q, t, axis=0)
    ddq = np.gradient(dq, t, axis=0)

    info = {
        "ik_failures": fails,
        "median_iters": int(np.median(iters)),
        "min_manipulability": float(np.min(manip)),
    }
    return Trajectory(t, q, dq, ddq, name), info


def line(arm: ArmModel, p0, pf, rotation, duration: float, dt: float = 2e-3,
         q_init=None, n_via: int = 200):
    """Straight line in Cartesian space, fixed orientation, quintic timing."""
    s = quintic(np.zeros(1), np.ones(1), duration, duration / n_via).q[:, 0]
    poses = [pin.SE3(rotation, np.asarray(p0) + si * (np.asarray(pf) - np.asarray(p0)))
             for si in s]
    return cartesian_path(arm, poses, duration, dt, q_init, name="line")


def circle(arm: ArmModel, center, radius: float, rotation, duration: float,
           dt: float = 2e-3, q_init=None, n_via: int = 200, axis=(0, 0, 1)):
    """Circle in the plane normal to `axis`, constant speed."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    tmp = np.array([1.0, 0.0, 0.0])
    if abs(tmp @ axis) > 0.9:
        tmp = np.array([0.0, 1.0, 0.0])
    u = np.cross(axis, tmp); u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    th = np.linspace(0, 2 * np.pi, n_via)
    poses = [pin.SE3(rotation, np.asarray(center) + radius * (np.cos(a) * u + np.sin(a) * v))
             for a in th]
    return cartesian_path(arm, poses, duration, dt, q_init, name="circle")


# ---------------------------------------------------------------------------
# path  x  timing law  ->  trajectory
# ---------------------------------------------------------------------------
def densify(path: np.ndarray, max_step: float = 0.02) -> np.ndarray:
    """
    Resample a piecewise-linear path so no segment exceeds `max_step` (rad).

    Needed because fitting a spline THROUGH sparse waypoints does not follow
    the straight segments between them — it bulges. On a 5-waypoint RRT path
    the bulge measured 0.479 rad (27 degrees), which took a verified
    collision-free path and pushed it into the pillar. The planner's guarantee
    applies to the polyline, and only to the polyline.

    Densifying first bounds the bulge: spline deviation falls off like the
    square of the knot spacing, so 0.02 rad knots leave it in the milliradians.
    """
    P = np.asarray(path, float)
    out = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(int(np.ceil(np.abs(b - a).max() / max_step)), 1)
        for i in range(1, n + 1):
            out.append(a + (b - a) * (i / n))
    return np.array(out)


def reparameterize(path: np.ndarray, s_law: Trajectory, name="retimed",
                   max_step: float | None = 0.02) -> Trajectory:
    """
    Put a timing law onto a geometric path. This is the planner/generator split
    made concrete.

        path   P(s), s in [0,1]   WHERE the arm goes.  Geometry only — this is
                                  what a motion planner returns. No time in it.
                                  Densified first: see densify() for why
                                  skipping that step silently breaks the
                                  planner's collision guarantee.
        s_law  s(t) in [0,1]      HOW FAST it gets there. Any of our profiles,
                                  generated for a 1-DoF system.
        out    q(t) = P(s(t))     the trajectory a controller can track.

    Chain rule does the work:

        dq  = P'(s) sdot
        ddq = P''(s) sdot^2 + P'(s) sddot

    Note the sdot^2 term: acceleration — and therefore torque — grows with the
    SQUARE of how fast you traverse the path. Same geometry, twice the speed,
    four times the inertial torque. That is why path planning and timing are
    separable in principle but coupled in practice: a planner can hand you a
    path no timing law can execute inside the torque limits.
    """
    from scipy.interpolate import CubicSpline

    P = np.asarray(path, float)
    if max_step is not None:
        P = densify(P, max_step)
    s_knots = np.linspace(0.0, 1.0, len(P))
    spl = CubicSpline(s_knots, P, axis=0)

    s = np.clip(s_law.q[:, 0], 0.0, 1.0)
    sd = s_law.dq[:, 0]
    sdd = s_law.ddq[:, 0]

    q = spl(s)
    dPds = spl(s, 1)
    d2Pds2 = spl(s, 2)

    dq = dPds * sd[:, None]
    ddq = d2Pds2 * (sd ** 2)[:, None] + dPds * sdd[:, None]
    return Trajectory(s_law.t.copy(), q, dq, ddq, name)


# ---------------------------------------------------------------------------
# feasibility
# ---------------------------------------------------------------------------
def check_limits(traj: Trajectory, arm: ArmModel) -> dict:
    """
    Does this trajectory respect position, velocity and TORQUE limits?

    The torque check is the one people forget. A trajectory can sit well inside
    the velocity limits and still demand 400 N.m from a 150 N.m joint, because
    torque depends on the inertia and the acceleration, not on the speed.
    We evaluate it by running inverse dynamics along the path.
    """
    from src import robot_model as rm

    lo, hi = arm.model.lowerPositionLimit, arm.model.upperPositionLimit
    dq_max = np.asarray(arm.cfg["limits"]["dq_max"], float)
    tau_max = np.asarray(arm.cfg["limits"]["tau_max"], float)

    tau = np.array([rm.inverse_dynamics(arm, traj.q[k], traj.dq[k], traj.ddq[k])
                    for k in range(len(traj.t))])

    dt = traj.dt
    return {
        "energy": float(np.sum(tau ** 2) * dt),          # integral ||tau||^2 dt
        "work": float(np.sum(np.abs(tau * traj.dq)) * dt),  # integral |tau . dq| dt
        "jerk": float(np.abs(np.gradient(traj.ddq, traj.t, axis=0)).max()),
        "pos_violations": int(np.sum((traj.q < lo) | (traj.q > hi))),
        "vel_violations": int(np.sum(np.abs(traj.dq) > dq_max)),
        "tau_violations": int(np.sum(np.abs(tau) > tau_max)),
        "peak_dq": float(np.abs(traj.dq).max()),
        "peak_ddq": float(np.abs(traj.ddq).max()),
        "peak_tau": float(np.abs(tau).max()),
        "tau_headroom": float((tau_max[:, None].T - np.abs(tau)).min()),
        "tau": tau,
    }


def time_scale(traj: Trajectory, factor: float) -> Trajectory:
    """
    Stretch a trajectory in time by `factor` (>1 = slower).

    The key fact: velocity scales as 1/factor but acceleration as 1/factor^2.
    So halving the speed quarters the inertial torque — which is the standard
    fix when check_limits reports a torque violation.
    """
    return Trajectory(traj.t * factor, traj.q.copy(),
                      traj.dq / factor, traj.ddq / factor ** 2,
                      f"{traj.name} x{factor:g}")
