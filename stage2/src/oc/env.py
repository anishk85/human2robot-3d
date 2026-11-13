"""MuJoCo pick-and-place task environment for the object-centric Stage 2.

UR5e (torque-controlled) + two-pad parallel jaw (force-controlled grip) from mpc_ws, a table whose
top is z = 0 in the arm base frame, one free object, and a visual-only goal pad so the place
target is *observable*. Observations are point clouds back-projected from a rendered depth image
(never synthetic noise), cropped to the workspace above the table, as in DP3.

Control interface (10 Hz): `step(tcp_pos, jaw_yaw, close)` solves IK for a top-down gripper whose
jaw axis is at `jaw_yaw` in the table plane, then tracks it for 0.1 s with PD + gravity at 500 Hz.

Success is physical: the object ends within `GOAL_TOL` of the goal in the plane, resting on the
table, with the jaws open. IK solve rate is reported only as a feasibility diagnostic.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import pinocchio as pin
import yaml

REPO = Path(__file__).resolve().parents[3]
MPC = REPO / "mpc_ws"
if str(MPC) not in sys.path:
    sys.path.insert(0, str(MPC))
from src import control, ik, robot_model as rm  # noqa: E402

OBJECTS = yaml.safe_load((Path(__file__).with_name("objects.yaml")).read_text())
SCENE_DIR = MPC / "robots" / "ur5e"            # generated XML must sit next to the include

CTRL_HZ = 10
GOAL_TOL = 0.03            # m, in-plane placement tolerance
GOAL_PAD_R = 0.035
GOAL_PAD_H = 0.004
TABLE_CLEAR = 0.002        # crop: drop points at or below table top + this
WORKSPACE = dict(x=(-0.45, 0.55), y=(0.15, 0.95), z=(TABLE_CLEAR, 0.45))
# region objects/goals may be placed in (reachable, top-down) -- see placements()
PLACE_REGION = dict(x=(-0.30, 0.35), y=(0.35, 0.70))
# Fixed BEFORE any training: synthetic demos only ever use TRAIN_REGION. "extrap" evaluation puts
# the object in the outer ring (PLACE_REGION minus TRAIN_REGION), never seen in training data.
TRAIN_REGION = dict(x=(-0.18, 0.22), y=(0.42, 0.63))


def in_region(xy, region) -> bool:
    return region["x"][0] <= xy[0] <= region["x"][1] and region["y"][0] <= xy[1] <= region["y"][1]

CAMERAS = {
    # front camera, opposite the arm, looking down at the workspace (like the human-demo phone)
    "front": dict(pos=(0.05, 1.25, 0.80), target=(0.02, 0.50, 0.0), fovy=50),
    # overhead, nearly top-down: matches the human-demo viewpoint
    "top": dict(pos=(0.02, 0.60, 1.20), target=(0.02, 0.52, 0.0), fovy=45),
}


def _lookat_quat(pos, target):
    """MuJoCo camera looks along its -z with +y up. Return wxyz quat for that frame."""
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    back = pos - target
    z = back / np.linalg.norm(back)
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([x, y, z], 1).reshape(-1))
    return q


def scene_xml(obj: str) -> str:
    spec = OBJECTS[obj]
    if spec["shape"] == "box":
        sx, sy, sz = (np.asarray(spec["size"]) / 2).tolist()
        geom = f'type="box" size="{sx} {sy} {sz}"'
        half_h = sz
    else:
        r, h = spec["size"]
        geom = f'type="cylinder" size="{r} {h / 2}"'
        half_h = h / 2
    rgba = " ".join(map(str, spec["rgba"]))
    cams = []
    for name, c in CAMERAS.items():
        q = _lookat_quat(c["pos"], c["target"])
        cams.append(f'<camera name="{name}" pos="{" ".join(map(str, c["pos"]))}" '
                    f'quat="{" ".join(f"{v:.6f}" for v in q)}" fovy="{c["fovy"]}"/>')
    return f"""<mujoco model="oc_{obj}">
  <include file="ur5e_torque_gripper.xml"/>
  <visual><headlight diffuse="0.6 0.6 0.6" ambient="0.2 0.2 0.2" specular="0 0 0"/>
    <global offwidth="640" offheight="480"/><map znear="0.05" zfar="5"/></visual>
  <worldbody>
    <light pos="0 0.5 1.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 0.05" pos="0 0 -0.74" rgba="0.2 0.25 0.3 1"/>
    <body name="table_top" pos="0.025 0.425 -0.02">
      <geom name="table_top" type="box" size="0.675 0.575 0.02" rgba="0.62 0.47 0.33 1"
            friction="1.0 0.01 0.001"/>
    </body>
    <body name="object" pos="0.05 0.5 {half_h + 0.001}">
      <freejoint name="object_free"/>
      <geom name="object" {geom} rgba="{rgba}" mass="{spec['mass']}"
            friction="{spec['friction']} 0.02 0.001" solref="0.004 1" solimp="0.95 0.99 0.001"/>
    </body>
    <body name="goal" mocap="true" pos="0.1 0.5 {GOAL_PAD_H / 2}">
      <geom name="goal_pad" type="cylinder" size="{GOAL_PAD_R} {GOAL_PAD_H / 2}"
            rgba="0.1 0.8 0.2 1" contype="0" conaffinity="0"/>
    </body>
    {''.join(cams)}
  </worldbody>
</mujoco>
"""


def top_down_R(jaw_yaw: float) -> np.ndarray:
    """Tool frame: z straight down, x (jaw travel axis) at `jaw_yaw` in the table plane."""
    x = np.array([np.cos(jaw_yaw), np.sin(jaw_yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return np.stack([x, np.cross(z, x), z], 1)


def wrap_jaw_yaw(yaw: float, ref: float = np.pi / 2) -> float:
    """A parallel jaw is symmetric under 180 deg: pick the equivalent yaw nearest `ref`."""
    return ref + (yaw - ref + np.pi / 2) % np.pi - np.pi / 2


@dataclass
class Obs:
    cloud: np.ndarray      # (N, 3) base-frame points above the table, workspace-cropped
    tcp: np.ndarray        # (3,)
    jaw_yaw: float
    jaw: float             # aperture, metres


class PickPlaceEnv:
    def __init__(self, obj: str = "cardbox", camera: str = "front", n_points: int = 512,
                 img_hw: tuple[int, int] = (240, 320), seed: int = 0):
        self.obj = obj
        self.spec = OBJECTS[obj]
        path = SCENE_DIR / f"scene_oc_{obj}.xml"
        path.write_text(scene_xml(obj))
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)
        self.arm = rm.load("ur5e")
        self.ctl = control.PDGravity(self.arm, kp=600.0, kd=50.0)
        self.camera = camera
        self.n_points = n_points
        self.rng = np.random.default_rng(seed)
        self._renderer = None
        self.img_hw = img_hw

        m = self.model
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        aid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        names = self.arm.cfg["joints"]
        self.arm_q = np.array([m.jnt_qposadr[jid(n)] for n in names])
        self.arm_v = np.array([m.jnt_dofadr[jid(n)] for n in names])
        self.arm_u = np.array([aid(n) for n in ("shoulder_pan", "shoulder_lift", "elbow",
                                                "wrist_1", "wrist_2", "wrist_3")])
        self.jaw_q = np.array([m.jnt_qposadr[jid(n)] for n in ("finger_left_joint", "finger_right_joint")])
        self.jaw_v = np.array([m.jnt_dofadr[jid(n)] for n in ("finger_left_joint", "finger_right_joint")])
        self.jaw_u = np.array([aid(n) for n in ("finger_left", "finger_right")])
        self.obj_q = m.jnt_qposadr[jid("object_free")]
        self.obj_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object")
        self.goal_mocap = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "goal")]
        self.tcp_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.att_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
        self.n_sub = int(round(1.0 / (CTRL_HZ * m.opt.timestep)))
        self.half_h = (self.spec["size"][2] if self.spec["shape"] == "box" else self.spec["size"][1]) / 2
        # grasp point offset in the flange frame (88 mm for this gripper), measured not assumed
        mujoco.mj_forward(m, self.data)
        pa, Ra = self._site(self.att_site)
        pt, _ = self._site(self.tcp_site)
        self.tcp_off = Ra.T @ (pt - pa)
        self.reset()

    # ------------------------------------------------------------------ state
    def _site(self, sid):
        return self.data.site_xpos[sid].copy(), self.data.site_xmat[sid].reshape(3, 3).copy()

    @property
    def q(self):
        return self.data.qpos[self.arm_q].copy()

    def object_pose(self) -> tuple[np.ndarray, float]:
        """(centre position, yaw about z)."""
        p = self.data.xpos[self.obj_body].copy()
        R = self.data.xmat[self.obj_body].reshape(3, 3)
        return p, float(np.arctan2(R[1, 0], R[0, 0]))

    def goal(self) -> np.ndarray:
        return self.data.mocap_pos[self.goal_mocap].copy()

    def jaw(self) -> float:
        return float(self.data.qpos[self.jaw_q].sum())

    def tcp(self) -> np.ndarray:
        return self._site(self.tcp_site)[0]

    # ------------------------------------------------------------------ reset
    def reset(self, obj_xy=(0.05, 0.50), obj_yaw: float = 0.0, goal_xy=(-0.15, 0.50),
              tcp_start=None, settle: float = 0.3) -> Obs:
        m, d = self.model, self.data
        mujoco.mj_resetDataKeyframe(m, d, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home"))
        d.qpos[self.obj_q:self.obj_q + 3] = [obj_xy[0], obj_xy[1], self.half_h + 0.0005]
        d.qpos[self.obj_q + 3:self.obj_q + 7] = [np.cos(obj_yaw / 2), 0, 0, np.sin(obj_yaw / 2)]
        d.mocap_pos[self.goal_mocap] = [goal_xy[0], goal_xy[1], GOAL_PAD_H / 2]
        mujoco.mj_forward(m, d)
        self.ik_fail = 0
        self.ik_total = 0
        self.max_obj_z = 0.0
        # move the arm to a start pose above the workspace (top-down, open) without physics
        start = np.asarray(tcp_start if tcp_start is not None else (0.0, 0.45, 0.25), float)
        r = self._ik(start, np.pi / 2, self.q)
        d.qpos[self.arm_q] = r.q
        d.qpos[self.jaw_q] = 0.045
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        self._q_d = r.q.copy()
        self._jaw_yaw = np.pi / 2
        self._close = 0.0
        for _ in range(int(settle * CTRL_HZ)):
            self._track(self._q_d, 0.0)
        self.obj_z0 = self.object_pose()[0][2]
        return self.observe()

    # ---------------------------------------------------------------- control
    def _ik(self, tcp_pos, jaw_yaw, q_init):
        R = top_down_R(jaw_yaw)
        flange = np.asarray(tcp_pos, float) - R @ self.tcp_off
        return ik.solve(self.arm, pin.SE3(R, flange), q_init=q_init)

    def _grip_ctrl(self, close: float):
        d = self.data
        if close > 0.5:
            d.ctrl[self.jaw_u] = (-12.0, -12.0)     # force-controlled squeeze
        else:
            jq, jv = d.qpos[self.jaw_q], d.qvel[self.jaw_v]
            d.ctrl[self.jaw_u] = 600.0 * (0.048 - jq) - 8.0 * jv

    def _track(self, q_d, close):
        d = self.data
        zeros = np.zeros(6)
        for _ in range(self.n_sub):
            q, dq = d.qpos[self.arm_q], d.qvel[self.arm_v]
            d.ctrl[self.arm_u] = self.ctl.tau(q, dq, q_d, zeros, zeros, 0.0)
            self._grip_ctrl(close)
            mujoco.mj_step(self.model, d)
        self.max_obj_z = max(self.max_obj_z, float(d.xpos[self.obj_body][2]))

    def step(self, tcp_pos, jaw_yaw: float, close: float, observe: bool = True):
        """One 10 Hz control step towards an absolute TCP target."""
        r = self._ik(tcp_pos, jaw_yaw, self._q_d)
        self.ik_total += 1
        if r.success or r.pos_error < 5e-3:
            self._q_d = r.q
        else:
            self.ik_fail += 1           # hold the last feasible joint target
        self._jaw_yaw, self._close = jaw_yaw, close
        self._track(self._q_d, close)
        return self.observe() if observe else None

    # ------------------------------------------------------------ observation
    def _get_renderer(self):
        if self._renderer is None:
            h, w = self.img_hw
            self._renderer = mujoco.Renderer(self.model, h, w)
            self._renderer.enable_depth_rendering()
        return self._renderer

    def depth_cloud(self, camera: str | None = None) -> np.ndarray:
        cam = camera or self.camera
        rnd = self._get_renderer()
        rnd.update_scene(self.data, camera=cam)
        depth = rnd.render()
        h, w = depth.shape
        cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        f = 0.5 * h / np.tan(np.deg2rad(self.model.cam_fovy[cid]) / 2)
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        ok = (depth > 0.05) & (depth < 4.0)
        z = depth[ok]
        pc = np.stack([(u[ok] - (w - 1) / 2) * z / f, -(v[ok] - (h - 1) / 2) * z / f, -z], 1)
        R = self.data.cam_xmat[cid].reshape(3, 3)
        return pc @ R.T + self.data.cam_xpos[cid]

    def observe(self) -> Obs:
        pts = self.depth_cloud()
        lo = np.array([WORKSPACE["x"][0], WORKSPACE["y"][0], WORKSPACE["z"][0]])
        hi = np.array([WORKSPACE["x"][1], WORKSPACE["y"][1], WORKSPACE["z"][1]])
        pts = pts[np.all((pts > lo) & (pts < hi), 1)]
        return Obs(cloud=fps(pts, self.n_points, self.rng).astype(np.float32),
                   tcp=self.tcp(), jaw_yaw=self._jaw_yaw, jaw=self.jaw())

    def render_rgb(self, camera: str = "front", hw=(480, 640)) -> np.ndarray:
        if not hasattr(self, "_rgb") or self._rgb_hw != hw:
            self._rgb = mujoco.Renderer(self.model, *hw)
            self._rgb_hw = hw
        self._rgb.update_scene(self.data, camera=camera)
        return self._rgb.render().copy()

    # ---------------------------------------------------------------- success
    def success(self) -> dict:
        p, _ = self.object_pose()
        g = self.goal()
        xy_err = float(np.linalg.norm(p[:2] - g[:2]))
        resting = abs(p[2] - self.obj_z0) < 0.01
        released = self._close < 0.5
        lifted = self.max_obj_z - self.obj_z0 > 0.02
        return dict(success=bool(xy_err < GOAL_TOL and resting and released and lifted),
                    xy_err=xy_err, resting=bool(resting), released=bool(released),
                    lifted=bool(lifted),
                    ik_fail_rate=self.ik_fail / max(self.ik_total, 1))


def fps(pts: np.ndarray, n: int, rng=None) -> np.ndarray:
    """Farthest point sampling (on a random pre-subsample of <=4n points for speed)."""
    rng = rng or np.random.default_rng()
    if len(pts) == 0:
        return np.zeros((n, 3), np.float32)
    if len(pts) <= n:
        return pts[rng.choice(len(pts), n, replace=True)]
    if len(pts) > 4 * n:
        pts = pts[rng.choice(len(pts), 4 * n, replace=False)]
    idx = np.zeros(n, int)
    idx[0] = rng.integers(len(pts))
    d = np.full(len(pts), np.inf)
    for i in range(1, n):
        d = np.minimum(d, np.sum((pts - pts[idx[i - 1]]) ** 2, 1))
        idx[i] = int(np.argmax(d))
    return pts[idx]


def placements(rng, n: int, min_sep: float = 0.15, region=PLACE_REGION, yaw_range=np.pi / 4,
               split: str | None = None):
    """Sample (obj_xy, obj_yaw, goal_xy) with object and goal at least `min_sep` apart.

    split: None -> both in `region`; "train"/"interp" -> both in TRAIN_REGION;
           "extrap" -> object in PLACE_REGION but outside TRAIN_REGION, goal anywhere in PLACE_REGION.
    """
    if split in ("train", "interp"):
        region = TRAIN_REGION
    out = []
    while len(out) < n:
        o = np.array([rng.uniform(*region["x"]), rng.uniform(*region["y"])])
        g = np.array([rng.uniform(*region["x"]), rng.uniform(*region["y"])])
        if split == "extrap":
            o = np.array([rng.uniform(*PLACE_REGION["x"]), rng.uniform(*PLACE_REGION["y"])])
            g = np.array([rng.uniform(*PLACE_REGION["x"]), rng.uniform(*PLACE_REGION["y"])])
            if in_region(o, TRAIN_REGION):
                continue
        if np.linalg.norm(o - g) < min_sep:
            continue
        out.append((o, float(rng.uniform(-yaw_range, yaw_range)), g))
    return out
