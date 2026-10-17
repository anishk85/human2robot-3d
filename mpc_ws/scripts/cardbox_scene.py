"""
Reconstructed cardbox scene: UR5e + parallel jaw + the table and box recovered
from the human demonstration video.

The arm config (config/ur5e.yaml) still points Pinocchio at the bare 6-dof
ur5e_torque.xml, so dynamics, IK and the planners are unchanged. Only the
MuJoCo scene carries the gripper and the props, which means nq is no longer 6:

    qpos = [ 6 arm | 2 jaw slides | 7 box free joint ]

so Plant's whole-vector helpers cannot be used directly. Index maps below.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import control, robot_model as rm  # noqa: E402

SCENE = ROOT / "robots/ur5e/scene_cardbox.xml"
PROP = "cardbox"      # the manipulated body; overridden per take


class CardboxScene:
    def __init__(self, scene=SCENE, keyframe="home"):
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        self.keyframe = keyframe
        self.arm = rm.load("ur5e")

        m = self.model

        def _id(objtype, name):
            # mj_name2id returns -1 for a miss, and numpy then happily indexes
            # the LAST element -- which silently aliased the jaw joints onto the
            # box free joint. Fail loudly instead.
            i = mujoco.mj_name2id(m, objtype, name)
            if i < 0:
                raise ValueError(f"no {objtype.name} named {name!r} in {scene}")
            return i

        jid = lambda n: _id(mujoco.mjtObj.mjOBJ_JOINT, n)
        aid = lambda n: _id(mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        names = self.arm.cfg["joints"]
        self.arm_q = np.array([m.jnt_qposadr[jid(n)] for n in names])
        self.arm_v = np.array([m.jnt_dofadr[jid(n)] for n in names])
        self.arm_u = np.array([aid(n) for n in ("shoulder_pan", "shoulder_lift", "elbow",
                                                "wrist_1", "wrist_2", "wrist_3")])

        # Two end-effectors with different control interfaces. The Robotiq 2F-85
        # is one tendon actuator (0 open .. 255 closed) driving a four-bar
        # linkage held by equality constraints; the simple gripper is two
        # torque-driven slides. Everything downstream talks to grip()/aperture()
        # so the retarget does not care which is mounted.
        self.robotiq = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR,
                                         "rq_fingers_actuator") >= 0
        if self.robotiq:
            self.grip_u = aid("rq_fingers_actuator")
            self.drive_q = np.array([m.jnt_qposadr[jid("rq_left_driver_joint")],
                                     m.jnt_qposadr[jid("rq_right_driver_joint")]])
            self.tcp_site = "rq_pinch"
            self.stroke = 0.085
        else:
            self.jaw_q = np.array([m.jnt_qposadr[jid(n)] for n in
                                   ("finger_left_joint", "finger_right_joint")])
            self.jaw_v = np.array([m.jnt_dofadr[jid(n)] for n in
                                   ("finger_left_joint", "finger_right_joint")])
            self.jaw_u = np.array([aid(n) for n in ("finger_left", "finger_right")])
            self.tcp_site = "tcp"
            self.stroke = 0.100
        self.free = [(m.jnt_qposadr[j], m.jnt_bodyid[j]) for j in range(m.njnt)
                     if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.reset()

        # Measure the grasp point's offset from the frame IK targets, rather
        # than carrying a constant: it is 88 mm for the simple gripper and
        # 155.8 mm for the Robotiq, and using one for the other misplaces every
        # grasp by 68 mm.
        pa, Ra = self.site("attachment_site")
        pt, _ = self.site(self.tcp_site)
        self.tcp_off = Ra.T @ (pt - pa)

    # -- state ---------------------------------------------------------------
    def reset(self):
        """
        Reset to the keyframe, then put every free body back where its XML said.

        A keyframe written for the arm alone leaves the free-joint block zeroed,
        which teleports the box to the world origin (under the table, inside the
        arm base). body_pos/body_quat still hold the authored pose, so restore
        from there.
        """
        m, d = self.model, self.data
        kid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, self.keyframe)
        if kid >= 0:
            mujoco.mj_resetDataKeyframe(m, d, kid)
        else:
            mujoco.mj_resetData(m, d)
        for adr, body in self.free:
            d.qpos[adr:adr + 3] = m.body_pos[body]
            d.qpos[adr + 3:adr + 7] = m.body_quat[body]
        d.ctrl[:] = 0.0
        mujoco.mj_forward(m, d)

    @property
    def q(self):
        return self.data.qpos[self.arm_q].copy()

    @property
    def dq(self):
        return self.data.qvel[self.arm_v].copy()

    def jaw(self):
        """Aperture in metres."""
        if self.robotiq:
            # driver joint 0 rad = fully open, 0.8 rad = closed
            f = float(np.mean(self.data.qpos[self.drive_q])) / 0.8
            return self.stroke * max(0.0, 1.0 - f)
        return float(self.data.qpos[self.jaw_q].sum())

    def body_pose(self, name):
        b = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        return self.data.xpos[b].copy(), self.data.xquat[b].copy()

    def site(self, name):
        s = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
        if s < 0:
            raise ValueError(f"no site named {name!r}")
        return self.data.site_xpos[s].copy(), self.data.site_xmat[s].reshape(3, 3).copy()

    # -- actuation -----------------------------------------------------------
    def grip(self, close: float, force: float = 10.0):
        """
        close in [0, 1]: 0 fully open, 1 fully closed.

        Closing is FORCE controlled, not position controlled: a position target
        of "shut" keeps driving the pads through whatever is between them, which
        is how the jaws ended up inside the bottle. Holding applies a constant
        force instead, so the pads stop where the object is.
        """
        close = float(np.clip(close, 0.0, 1.0))
        if self.robotiq:
            self.data.ctrl[self.grip_u] = 255.0 * close
        elif close > 0.5:
            self.data.ctrl[self.jaw_u] = (-abs(force), -abs(force))
        else:
            target = self.stroke * (1.0 - close)
            jq = self.data.qpos[self.jaw_q]
            jv = self.data.qvel[self.jaw_v]
            self.data.ctrl[self.jaw_u] = 600.0 * (target / 2 - jq) - 8.0 * jv

    def step(self, tau_arm, close=None):
        """Arm ctrl IS torque (all <motor>). The gripper is set via grip()."""
        self.data.ctrl[self.arm_u] = tau_arm
        if close is not None:
            self.grip(close)
        mujoco.mj_step(self.model, self.data)


def hold(scene, seconds=2.0, kp=400.0, kd=40.0, jaw_open=0.045):
    """
    Keep the arm at its current posture with PD+gravity from src/control.py.

    The 0.7 kg gripper is not in the Pinocchio model, so gravity_torque under-
    compensates by its wrist load and a few mm of droop is expected.
    """
    ctl = control.PDGravity(scene.arm, kp=kp, kd=kd)
    q_d = scene.q.copy()
    zeros = np.zeros(6)
    dt = scene.model.opt.timestep
    jaw_kp, jaw_kd = 200.0, 5.0
    for _ in range(int(seconds / dt)):
        tau = ctl.tau(scene.q, scene.dq, q_d, zeros, zeros, dt)
        scene.step(tau, close=0.0)
    return q_d


if __name__ == "__main__":
    s = CardboxScene()
    print(f"model: {s.model.nbody} bodies  nq={s.model.nq}  nu={s.model.nu}  "
          f"{s.model.ngeom} geoms  dt={s.model.opt.timestep}")
    p0, _ = s.body_pose("cardbox")
    tcp0, R0 = s.site(s.tcp_site)
    print(f"at reset   box {np.round(p0, 4)}  tcp {np.round(tcp0, 4)}  jaw {s.jaw()*1000:.0f}mm")

    q_d = hold(s, 2.0)
    p1, _ = s.body_pose("cardbox")
    tcp1, _ = s.site(s.tcp_site)
    print(f"after 2 s  box {np.round(p1, 4)}  tcp {np.round(tcp1, 4)}  jaw {s.jaw()*1000:.0f}mm")
    print(f"  box drift {np.linalg.norm(p1 - p0)*1000:6.2f} mm   "
          f"arm droop {np.rad2deg(np.abs(s.q - q_d)).max():5.2f} deg   "
          f"tcp droop {np.linalg.norm(tcp1 - tcp0)*1000:5.2f} mm")
    print(f"  box top at z = {(p1[2] + 0.0379)*100:.2f} cm above arm base "
          f"(table top is at z = -0.0 cm)")
