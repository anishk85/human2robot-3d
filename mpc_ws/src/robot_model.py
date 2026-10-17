"""
Arm model — the controller's *belief* about the robot.

One rule for this file: nothing is hard-coded to 6 DoF. Every function takes
(arm) and reads dimensions from the model. Swapping ur5e.yaml for gen3.yaml
must change nothing here.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pinocchio as pin
import yaml

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class ArmModel:
    model: pin.Model
    data: pin.Data
    cfg: dict
    ee_frame_id: int

    @property
    def nq(self) -> int:
        """Size of the configuration vector q."""
        return self.model.nq

    @property
    def nv(self) -> int:
        """Size of the velocity vector dq. Equals nq only for simple joints."""
        return self.model.nv


def _mjcf_base_placement(path: Path) -> pin.SE3:
    """
    Recover the pose of the MJCF root body.

    Pinocchio's MJCF parser drops the pos/quat of a static root body: the body
    is welded to the world and gets absorbed when building a fixed-base model,
    taking its orientation with it. MuJoCo keeps it. The menagerie UR5e has

        <body name="base" quat="0 0 0 -1">      # pi about z

    so without this the two engines disagree by 180 degrees and every FK
    comparison fails with x,y negated. Neither library is wrong — the
    information simply doesn't survive the import, so we re-inject it.

    MuJoCo quaternion order is (w, x, y, z).
    """
    import xml.etree.ElementTree as ET

    root = ET.parse(path).getroot()
    world = root.find("worldbody")
    if world is None:
        return pin.SE3.Identity()
    body = world.find("body")
    if body is None:
        return pin.SE3.Identity()

    pos = np.fromstring(body.get("pos", "0 0 0"), sep=" ")
    w, x, y, z = np.fromstring(body.get("quat", "1 0 0 0"), sep=" ")
    rot = pin.Quaternion(w, x, y, z).normalized().matrix()
    return pin.SE3(rot, pos)


def load(config_name: str = "ur5e") -> ArmModel:
    """Load an arm from config/<name>.yaml into Pinocchio, via MJCF."""
    cfg = yaml.safe_load((ROOT / "config" / f"{config_name}.yaml").read_text())

    path = ROOT / cfg["model"]
    if not path.exists():
        raise FileNotFoundError(f"model not found: {path}")

    # Format is decided by the extension, so a URDF can be dropped into the
    # config with no other change. The dynamics code downstream never knows
    # which parser produced the model.
    suffix = path.suffix.lower()
    if suffix == ".urdf":
        model = pin.buildModelFromUrdf(str(path))
    elif suffix == ".xml":
        model = pin.buildModelFromMJCF(str(path))
        # Re-apply the root-body placement the MJCF parser drops. Composing it
        # into the first joint's placement propagates it through the whole
        # tree, so every frame, Jacobian and gravity term is in world frame.
        base = _mjcf_base_placement(path)
        if not np.allclose(base.homogeneous, np.eye(4)):
            model.jointPlacements[1] = base * model.jointPlacements[1]
    else:
        raise ValueError(f"unsupported model format {suffix!r}: {path}")

    data = model.createData()

    ee_name = cfg["ee_frame"]
    if not model.existFrame(ee_name):
        names = [f.name for f in model.frames]
        raise ValueError(f"ee_frame '{ee_name}' not in model.\nAvailable: {names}")

    return ArmModel(model, data, cfg, model.getFrameId(ee_name))


def describe(arm: ArmModel) -> str:
    """Dump the model. Run this FIRST on any new robot, before writing physics."""
    m = arm.model
    out = [
        f"nq (config)   : {m.nq}",
        f"nv (velocity) : {m.nv}",
        f"njoints       : {m.njoints}   (index 0 is the 'universe' root)",
        f"nframes       : {m.nframes}",
        f"gravity       : {m.gravity.linear}",
        "",
        "JOINTS                        type          idx_q nq  idx_v nv",
    ]
    for j in range(m.njoints):
        jm = m.joints[j]
        out.append(
            f"  [{j}] {m.names[j]:<24} {jm.shortname():<13} "
            f"{jm.idx_q:<5} {jm.nq:<3} {jm.idx_v:<5} {jm.nv}"
        )
    out += ["", "LIMITS (from the model file)",
            f"  q_min  : {np.round(m.lowerPositionLimit, 3)}",
            f"  q_max  : {np.round(m.upperPositionLimit, 3)}",
            f"  dq_max : {np.round(m.velocityLimit, 3)}",
            f"  tau_max: {np.round(m.effortLimit, 3)}",
            "", "FRAMES"]
    for f in m.frames:
        out.append(f"  {f.name:<28} type={str(f.type):<22} parent_joint={f.parentJoint}")
    return "\n".join(out)


# ----------------------------------------------------------------------------
# YOUR TURN — one per session, after we talk it through.
# ----------------------------------------------------------------------------

def forward_kinematics(arm: ArmModel, q: np.ndarray, frame_id: int | None = None) -> pin.SE3:
    """
    Pose of a frame in world coordinates, given the joint configuration.

    Two stages, and knowing why there are two is the whole lesson:

      forwardKinematics(model, data, q)
          walks the kinematic tree and fills data.oMi[j] — the placement of
          every JOINT.  Joints are what q parameterises.

      updateFramePlacements(model, data)
          fills data.oMf[f] — the placement of every FRAME.  A frame is rigidly
          bolted to its parent joint by a constant offset (model.frames[f].placement),
          so this stage is just  oMf = oMi[parent] * placement.  No trigonometry.

    'attachment_site' is a frame, not a joint, which is exactly why we need
    both stages. (pin.framesForwardKinematics does the two in one call.)

    Naming convention: oMf reads "the transform from frame f to the origin o",
    i.e. the pose of f expressed in the world. Pinocchio uses this aMb notation
    everywhere, and it composes left-to-right: oMa * aMb == oMb.
    """
    fid = arm.ee_frame_id if frame_id is None else frame_id
    pin.forwardKinematics(arm.model, arm.data, q)
    pin.updateFramePlacement(arm.model, arm.data, fid)
    return arm.data.oMf[fid].copy()


def jacobian(
    arm: ArmModel,
    q: np.ndarray,
    frame_id: int | None = None,
    reference=pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
) -> np.ndarray:
    """
    6 x nv frame Jacobian:  [v; omega] = J(q) @ dq.

    Rows 0:3 are linear velocity, rows 3:6 angular velocity.

    THE FRAME CONVENTION — the part that bites people
    -------------------------------------------------
    Pinocchio offers three references, and they are genuinely different maps:

    LOCAL
        Velocity of the frame, expressed in THE FRAME'S OWN axes. Those axes
        rotate with the tool. Useful for tool-relative commands ("push along
        my own z"), wrong for world-frame servoing.

    WORLD
        The spatial velocity (twist) of the rigid body, expressed at the WORLD
        ORIGIN. The linear part is the velocity of the imaginary point of the
        body currently coincident with the origin — a virtual extension of the
        arm, generally somewhere inside the floor. It is NOT the velocity of
        the tool. This is the classic trap: the numbers look plausible and the
        servo drifts in a way that depends on where the robot sits in the world.

    LOCAL_WORLD_ALIGNED
        Velocity OF THE FRAME'S ORIGIN, expressed in world-ALIGNED axes.
        Position of the point is the tool; orientation of the axes is the world.
        This is what you want for  v_des = K (p_target - p_current)  computed
        in world coordinates, so it is our default.

    The three agree only when the frame's origin coincides with the world
    origin and its axes coincide with the world axes — i.e. essentially never.
    """
    fid = arm.ee_frame_id if frame_id is None else frame_id
    pin.computeJointJacobians(arm.model, arm.data, q)
    pin.updateFramePlacements(arm.model, arm.data)
    return pin.getFrameJacobian(arm.model, arm.data, fid, reference)


def mass_matrix(arm: ArmModel, q: np.ndarray) -> np.ndarray:
    """
    M(q): the joint-space inertia matrix, nv x nv.

    Computed by the Composite Rigid Body Algorithm, O(n^2). M[i][j] is the
    torque needed at joint i to produce unit acceleration at joint j with the
    arm at rest — so the off-diagonal entries ARE the dynamic coupling. Moving
    the elbow alone requires shoulder torque; that fact lives in M[1][2].

    Always symmetric positive-definite. CRBA fills only the upper triangle for
    speed, so we mirror it — forgetting this is a classic source of asymmetric-
    matrix bugs that only show up when you invert it.
    """
    M = pin.crba(arm.model, arm.data, q)
    return np.triu(M) + np.triu(M, 1).T


def coriolis_torque(arm: ArmModel, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
    """
    C(q,dq) @ dq: the velocity-dependent term (Coriolis + centrifugal).

    Pinocchio gives the "non-linear effects" nle = C(q,dq)dq + g(q) in one
    pass, so the Coriolis term is that minus gravity. This is the cheap route
    and the one to use in a controller.

    Note it is quadratic in velocity: double the speed, quadruple this term.
    At the slow speeds a PID-tuned arm usually runs it is negligible, which is
    exactly why people get away with ignoring it — until the arm moves fast.
    """
    nle = pin.nonLinearEffects(arm.model, arm.data, q, dq)
    return nle - pin.computeGeneralizedGravity(arm.model, arm.data, q)


def coriolis_matrix(arm: ArmModel, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
    """
    C(q,dq) itself, nv x nv. Rarely needed in a controller (the vector C@dq is
    enough and cheaper), but required if you want to verify the skew-symmetry
    property  dM/dt - 2C  = skew-symmetric, which underpins the standard
    Lyapunov stability proofs for manipulator control.
    """
    pin.computeCoriolisMatrix(arm.model, arm.data, q, dq)
    return arm.data.C.copy()


def forward_dynamics(arm: ArmModel, q, dq, tau) -> np.ndarray:
    """
    ddq = M(q)^-1 (tau - C(q,dq)dq - g(q)).

    The Articulated Body Algorithm, O(n) — it never forms or inverts M. This
    is what a simulator integrates, and what an MPC shooting method calls at
    every node of the horizon.
    """
    return pin.aba(arm.model, arm.data, q, dq, tau).copy()


def gravity_torque(arm: ArmModel, q: np.ndarray) -> np.ndarray:
    """
    g(q): the torque each joint must produce just to hold the arm still.

    It is inverse dynamics with zero velocity and zero acceleration:
        tau = M(q)*0 + C(q,0)*0 + g(q) = g(q)

    Depends on q only — the arm is heaviest to hold when extended horizontally,
    free when hanging vertically. That configuration dependence is exactly why
    a fixed feed-forward constant cannot work and a *model* is required.
    """
    return pin.computeGeneralizedGravity(arm.model, arm.data, q).copy()


def inverse_dynamics(arm: ArmModel, q, dq, ddq) -> np.ndarray:
    """
    tau = M(q)ddq + C(q,dq)dq + g(q)   — the equation, in one call.

    This is the Recursive Newton-Euler Algorithm, O(n). It never builds M.
    It sweeps outward propagating velocity and acceleration, then inward
    propagating force, and drops out tau.

    WHY NOT JUST USE THIS EVERYWHERE, instead of crba/nle separately:
    RNEA answers "what torque gives this acceleration" — perfect for computed
    torque, where ddq_des is known. It cannot answer "what acceleration does
    this torque give" (that is forward_dynamics / aba), and it cannot hand you
    M as a matrix. You need M explicitly when a solver wants it as a block in
    a KKT system, or when you weight a cost by inertia. Use rnea in the
    controller; use crba when something downstream needs the matrix.
    """
    return pin.rnea(arm.model, arm.data, q, dq, ddq).copy()


if __name__ == "__main__":
    print(describe(load("ur5e")))
