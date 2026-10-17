"""
Inverse kinematics — given a desired tool pose, find joint angles.

Method: damped least squares (Levenberg-Marquardt) on the frame error,
iterating with the Jacobian we already validated.

    q <- q (+) alpha * J^T (J J^T + lambda^2 I)^-1 * e

Three design choices worth understanding, because each one is a trap:

1. THE ERROR IS A TWIST, NOT A SUBTRACTION.
   Poses live in SE(3), a manifold, not a vector space. You cannot subtract
   two poses. The correct error is the twist that carries the current pose to
   the desired one:
        e = log6( oMf^-1 * oMdes )           (6-vector: [v; omega])
   Naive "position difference + Euler angle difference" breaks near +/-pi and
   is not a consistent metric.

2. DAMPING, NOT THE PSEUDOINVERSE.
   Plain J^+ blows up at singularities: J loses rank, the inverse becomes
   enormous, and the solver commands joint velocities of 10^6 rad/s. The
   damping term lambda^2 I bounds the step, trading exactness for stability.
   Near a singularity you get a smaller, safer step instead of a divergence.

3. THE UPDATE IS A MANIFOLD OPERATION.
   q <- pin.integrate(model, q, dq), not q + dq. For a revolute arm these
   coincide, but for any robot with a quaternion joint (mobile base, free-
   flyer) plain addition silently produces an invalid configuration. Writing
   it correctly now means the Gen3/mobile-manipulator swap costs nothing.

A NOTE ON SOLUTIONS
A 6-DoF arm generally has up to 8 distinct joint configurations reaching the
same pose (shoulder left/right, elbow up/down, wrist flipped). This solver
returns the one nearest the seed. That is a feature, not a limitation, but it
means you must never test IK by checking that it recovers the original q --
only that the resulting POSE matches. See tests/test_ik.py.
"""
from dataclasses import dataclass

import numpy as np
import pinocchio as pin

from src.robot_model import ArmModel


def default_seed(arm: ArmModel) -> np.ndarray:
    """
    A sane starting configuration.

    NOT pin.neutral(). For the UR5e, q = 0 is the fully-extended arm, which is
    an exact kinematic singularity: sigma_min(J) ~ 1e-18, condition number
    ~1e16, manipulability exactly 0. Damped least squares will not diverge
    there, but it cannot escape either — it stalls, and every solve from a
    neutral seed silently needs random restarts to succeed.

    The configured 'home' posture is a normal working pose (manipulability
    0.082, condition number 8.3) and converges in a handful of iterations.
    """
    posture = arm.cfg.get("postures", {}).get("home")
    if posture is not None:
        return np.array(posture, dtype=float)
    return pin.neutral(arm.model)


@dataclass
class IKResult:
    q: np.ndarray           # solution (or best effort if not converged)
    success: bool
    iterations: int
    pos_error: float        # metres
    rot_error: float        # radians
    message: str
    manipulability: float = float("nan")   # sqrt(det(J J^T)) at the solution

    @property
    def near_singular(self) -> bool:
        """
        Below ~1e-3 the Jacobian is effectively rank-deficient. Such a solution
        may still be geometrically valid, but damping caps the precision the
        solver can reach (typically ~1e-5 m instead of 1e-6), and a controller
        asked to move away from it will need large joint velocities for small
        Cartesian motion. Always check this before trusting a solution.
        """
        return self.manipulability < 1e-3


def pose_error(arm: ArmModel, q: np.ndarray, target: pin.SE3,
               frame_id: int | None = None) -> np.ndarray:
    """
    6-vector twist carrying the current frame pose to the target.
    Expressed in LOCAL_WORLD_ALIGNED, to match our Jacobian convention.
    """
    fid = arm.ee_frame_id if frame_id is None else frame_id
    pin.forwardKinematics(arm.model, arm.data, q)
    pin.updateFramePlacement(arm.model, arm.data, fid)
    current = arm.data.oMf[fid]

    # Linear part: plain difference of origins, in world axes. This is the
    # error that pairs with the TRANSLATIONAL rows of a LOCAL_WORLD_ALIGNED
    # Jacobian, because those rows are exactly d(p_frame)/dq in world axes.
    #
    # NOT the first three components of log6(current^-1 * target). The SE(3)
    # logarithm's linear part is a screw translation: it mixes rotation into
    # translation, so whenever the orientation error is large it points
    # somewhere other than "toward the target". Using it is the classic reason
    # position-only IK mysteriously fails while full-pose IK works.
    e_lin = target.translation - current.translation

    # Angular part: the rotation vector taking the current orientation to the
    # desired one, expressed in world axes.
    e_ang = pin.log3(target.rotation @ current.rotation.T)

    return np.concatenate([e_lin, e_ang])


def solve(
    arm: ArmModel,
    target: pin.SE3,
    q_init: np.ndarray | None = None,
    frame_id: int | None = None,
    position_only: bool = False,
    free_rot_axis: np.ndarray | None = None,
    max_iter: int = 200,
    pos_tol: float = 1e-5,
    rot_tol: float = 1e-5,
    damping: float = 1e-4,
    step: float = 1.0,
    respect_limits: bool = True,
    line_search_steps: int = 10,
    reg_threshold: float = 0.1,
    reg_strength: float = 3e-2,
    max_update_norm: float = 2.0,
    history: list | None = None,
) -> IKResult:
    """
    Solve IK for `target`, warm-started from `q_init` (default: neutral).

    position_only=True ignores orientation — useful for a 6-DoF arm asked to
    reach a point, where demanding a full pose may be infeasible.
    """
    model, data = arm.model, arm.data
    fid = arm.ee_frame_id if frame_id is None else frame_id
    q = default_seed(arm) if q_init is None else np.array(q_init, dtype=float)

    rows = slice(0, 3) if position_only else slice(0, 6)
    # Selection matrix for the partially-constrained case. Rotation error along the freed axis is
    # projected out of both the residual and the Jacobian, so the solver neither sees it nor tries
    # to correct it.
    S = None
    if free_rot_axis is not None and not position_only:
        a_t = np.asarray(free_rot_axis, float)
        a_t = a_t / (np.linalg.norm(a_t) + 1e-12)
        a_w = target.rotation @ a_t                       # the freed axis, in world coordinates
        P = np.eye(3) - np.outer(a_w, a_w)
        S = np.zeros((6, 6))
        S[:3, :3] = np.eye(3)
        S[3:, 3:] = P
    lo, hi = model.lowerPositionLimit, model.upperPositionLimit
    lam = damping          # adaptive, Levenberg-Marquardt style

    for it in range(max_iter):
        e_full = pose_error(arm, q, target, fid)
        pos_err = float(np.linalg.norm(e_full[:3]))
        rot_err = float(np.linalg.norm(e_full[3:]))

        if history is not None:
            history.append((pos_err, rot_err))

        if S is not None:
            rot_err = float(np.linalg.norm(S[3:, 3:] @ e_full[3:]))
        converged = pos_err < pos_tol and (position_only or rot_err < rot_tol)
        if converged:
            return IKResult(q, True, it, pos_err, rot_err, "converged",
                            manipulability(arm, q, fid))

        J = pin.computeFrameJacobian(
            model, data, q, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )[rows]
        e = e_full[rows]
        if S is not None:
            J = S @ J
            e = S @ e

        # ERROR-ADAPTIVE DAMPING.
        # Far from the target the linearisation is poor, so damp hard and take
        # a short, steepest-descent-like step. Close in, drop the damping and
        # let it become Newton-like for quadratic convergence.
        # (dm_control does the same thing: regularization_strength=3e-2 while
        #  err_norm > 0.1, ~0 below. Using a fixed 1e-4 throughout, as we did
        #  first, overshoots when far and costs about half the targets.)
        err_norm = float(np.linalg.norm(e))
        lam_eff = max(lam, reg_strength) if err_norm > reg_threshold else lam

        JJt = J @ J.T
        dq = J.T @ np.linalg.solve(JJt + lam_eff * np.eye(JJt.shape[0]), e)

        # Clip the update. A single huge joint step leaves the region where
        # the Jacobian means anything.
        n = np.linalg.norm(dq)
        if n > max_update_norm:
            dq *= max_update_norm / n

        # BACKTRACKING LINE SEARCH.
        # The DLS step is a linearisation; a full step can overshoot and make
        # the error worse, and a fixed step size then oscillates or stalls.
        # Halve the step until the error actually decreases. Without this the
        # solver loses roughly half its targets to stalls -- measured against
        # dm_control's qpos_from_site_pose, which does the same thing.
        cost = np.linalg.norm(e)
        alpha = step
        improved = False
        for _ in range(line_search_steps):
            q_try = pin.integrate(model, q, alpha * dq)
            if respect_limits:
                q_try = np.clip(q_try, lo, hi)
            e_try = pose_error(arm, q_try, target, fid)[rows]
            if S is not None:
                e_try = S @ e_try
            if np.linalg.norm(e_try) < cost:
                q, improved = q_try, True
                break
            alpha *= 0.5

        if improved:
            # Going well: trust the linearisation more.
            lam = max(lam * 0.7, damping)
        else:
            # Even the smallest step failed. Raise damping, which shortens and
            # rotates the step toward steepest descent, and take it anyway so
            # we are not frozen.
            lam = min(lam * 4.0, 1e3)
            q_try = pin.integrate(model, q, alpha * dq)
            q = np.clip(q_try, lo, hi) if respect_limits else q_try
            if lam >= 1e3:
                break

    e_full = pose_error(arm, q, target, fid)
    w = manipulability(arm, q, fid)
    pos_err = float(np.linalg.norm(e_full[:3]))
    rot_err = float(np.linalg.norm(e_full[3:]))
    if w < 1e-3:
        msg = (f"stalled at a near-singular configuration (w={w:.1e}); "
               f"residual {pos_err:.1e} m is likely the best achievable there")
    else:
        msg = "max_iter reached — target may be unreachable or the seed is poor"
    return IKResult(q, False, max_iter, pos_err, rot_err, msg, w)


def solve_multistart(
    arm: ArmModel,
    target: pin.SE3,
    n_starts: int = 12,
    seed: int = 0,
    **kwargs,
) -> IKResult:
    """
    Random restarts. The DLS iteration is a local method, so a bad seed can
    stall in a local minimum or converge to an awkward branch. Cheap insurance
    when you need *a* solution rather than the nearest one.
    """
    rng = np.random.default_rng(seed)
    lo = np.maximum(arm.model.lowerPositionLimit, -np.pi)
    hi = np.minimum(arm.model.upperPositionLimit, np.pi)

    best: IKResult | None = None
    for k in range(n_starts):
        q0 = default_seed(arm) if k == 0 else rng.uniform(lo, hi)
        r = solve(arm, target, q_init=q0, **kwargs)
        if r.success:
            return r
        if best is None or (r.pos_error + r.rot_error) < (best.pos_error + best.rot_error):
            best = r
    assert best is not None
    return best


def solve_collision_free(
    arm: ArmModel,
    target: pin.SE3,
    collision_model,
    n_starts: int = 24,
    seed: int = 0,
    prefer_near=None,
    **kwargs,
) -> IKResult:
    """
    IK that returns a solution which is both accurate AND collision-free.

    solve_multistart stops at the first branch that reaches the pose, which
    may put the elbow through a wall. A 6-DoF arm has up to 8 branches per
    pose, so when one is blocked another usually is not — but only if you
    check. Reaching behind an obstacle is exactly where this matters: IK
    succeeded at both place goals in the workcell and both solutions had the
    arm intersecting the door posts.

    `prefer_near`: among the free solutions, return the one closest to this
    configuration. Keeps a sequence of waypoints on one branch instead of
    flipping the wrist between them.
    """
    rng = np.random.default_rng(seed)
    lo = np.maximum(arm.model.lowerPositionLimit, -np.pi)
    hi = np.minimum(arm.model.upperPositionLimit, np.pi)

    found: list[IKResult] = []
    best_blocked: IKResult | None = None
    for k in range(n_starts):
        q0 = default_seed(arm) if k == 0 else rng.uniform(lo, hi)
        r = solve(arm, target, q_init=q0, **kwargs)
        if not r.success:
            continue
        if collision_model.is_free(r.q):
            found.append(r)
            if prefer_near is None:
                return r
        elif best_blocked is None:
            best_blocked = r

    if found:
        if prefer_near is not None:
            ref = np.asarray(prefer_near, float)
            found.sort(key=lambda r: float(
                np.abs(pin.difference(arm.model, ref, r.q)).max()))
        return found[0]

    if best_blocked is not None:
        best_blocked.success = False
        best_blocked.message = ("pose reachable but every branch tried was in "
                                "collision")
        return best_blocked
    return solve(arm, target, **kwargs)


def manipulability(arm: ArmModel, q: np.ndarray, frame_id: int | None = None) -> float:
    """
    Yoshikawa's index, sqrt(det(J J^T)).

    Zero exactly at a singularity. Worth logging alongside IK solutions: a
    technically valid solution sitting at w ~ 0 is one the arm cannot move
    away from in some direction, and a controller will fight it.
    """
    J = arm_jacobian(arm, q, frame_id)
    return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))


def arm_jacobian(arm: ArmModel, q: np.ndarray, frame_id: int | None = None) -> np.ndarray:
    fid = arm.ee_frame_id if frame_id is None else frame_id
    return pin.computeFrameJacobian(
        arm.model, arm.data, q, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
    )
