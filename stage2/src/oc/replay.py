"""Keypose execution and the replay baselines.

A `Skill` is the object-centric description of one pick-and-place demonstration:
  * in-plane approach offset and path shape relative to the object,
  * lift / carry / place heights (from object geometry, since monocular depth is too noisy),
  * a transport via-path expressed in the canonical (grasp -> release) frame,
  * timing (steps per segment) and the gripper schedule.

`skill.keyposes(obj_xy, obj_yaw, goal_xy)` composes it with a scene, giving absolute TCP waypoints.
Baselines:
  B0  placement-blind replay: compose with the *demo's* object/goal, ignoring the new scene.
  B1  object-relative replay (DITTO/ORION style, open loop): compose with the observed scene.
B1 is also the synthetic-demo generator (generate.py), recording every executed step.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .env import OBJECTS, PickPlaceEnv, placements, wrap_jaw_yaw

MAX_STEP = 0.012      # m per 10 Hz control step (12 cm/s), keeps IK targets close


@dataclass
class Skill:
    name: str = "oracle"
    approach_h: float = 0.10          # above object top, before descending
    lift_h: float = 0.10              # carry clearance above object top
    via: list = field(default_factory=list)   # [(s, lateral, extra_h)] in canonical frame, s in [0,1]
    approach_off: list = field(default_factory=lambda: [0.0, 0.0])  # pre-grasp in-plane offset (along, lateral) m
    carry_speed: float = 0.12         # m/s for every Cartesian move
    close_steps: int = 6
    open_steps: int = 5
    demo_obj_xy: tuple = (0.05, 0.50)  # where the source demo picked (for B0)
    demo_obj_yaw: float = 0.0
    demo_goal_xy: tuple = (-0.15, 0.50)

    def grasp_z(self, obj: str) -> float:
        s = OBJECTS[obj]
        top = s["size"][2] if s["shape"] == "box" else s["size"][1]
        return max(top - 0.025, 0.03)

    def jaw_yaw(self, obj: str, obj_yaw: float) -> float:
        # box: close across the short (local y) side; cylinder: any, keep wrist near neutral
        if OBJECTS[obj]["shape"] == "box":
            return wrap_jaw_yaw(obj_yaw + np.pi / 2)
        return np.pi / 2

    def keyposes(self, obj: str, obj_xy, obj_yaw, goal_xy):
        """List of (tcp_xyz, jaw_yaw, close, hold_steps). hold_steps>0 = dwell, else move."""
        s = OBJECTS[obj]
        top = s["size"][2] if s["shape"] == "box" else s["size"][1]
        gz = self.grasp_z(obj)
        yaw = self.jaw_yaw(obj, obj_yaw)
        o = np.array([*obj_xy, 0.0])
        g = np.array([*goal_xy, 0.0])
        # canonical frame: x along object->goal, y lateral, z up
        d = g[:2] - o[:2]
        L = np.linalg.norm(d) + 1e-9
        ex = np.array([*(d / L), 0.0])
        ey = np.array([-ex[1], ex[0], 0.0])
        pre = o + self.approach_off[0] * ex + self.approach_off[1] * ey
        above_o = pre + [0, 0, top + self.approach_h]
        grasp = o + [0, 0, gz]
        lift = o + [0, 0, top + self.lift_h]
        above_g = g + [0, 0, top + self.lift_h]
        place = g + [0, 0, gz + 0.004]
        # pads reach 28 mm below the TCP: finish any lateral approach with pads above the object top
        kp = [(above_o, yaw, 0.0, 0), (o + [0, 0, top + 0.04], yaw, 0.0, 0), (grasp, yaw, 0.0, 0),
              (grasp, yaw, 1.0, self.close_steps), (lift, yaw, 1.0, 0)]
        for sv, lat, dh in self.via:
            p = lift + sv * (above_g - lift) + lat * L * ey + [0, 0, dh]
            kp.append((p, yaw, 1.0, 0))
        kp += [(above_g, yaw, 1.0, 0), (place, yaw, 1.0, 0), (place, yaw, 0.0, self.open_steps),
               (place + [0, 0, self.approach_h], yaw, 0.0, 0)]
        return kp


def densify(keyposes, start_tcp, start_yaw, max_step=MAX_STEP):
    """Expand keyposes into per-control-step (tcp, jaw_yaw, close) targets."""
    out = []
    cur, cyaw = np.asarray(start_tcp, float), start_yaw
    for tgt, yaw, close, hold in keyposes:
        tgt = np.asarray(tgt, float)
        if hold > 0:
            out += [(tgt.copy(), yaw, close)] * hold
        else:
            n = max(1, int(np.ceil(np.linalg.norm(tgt - cur) / max_step)),
                    int(np.ceil(abs(yaw - cyaw) / np.deg2rad(8))))
            for i in range(1, n + 1):
                a = i / n
                out.append((cur + a * (tgt - cur), cyaw + a * (yaw - cyaw), close))
        cur, cyaw = tgt, yaw
    return out


def execute(env: PickPlaceEnv, skill: Skill, obj_xy, obj_yaw, goal_xy, record=False,
            frames=None, blind=False):
    """Run one episode open-loop. Returns (success_dict, trajectory-or-None)."""
    obs = env.reset(obj_xy=obj_xy, obj_yaw=obj_yaw, goal_xy=goal_xy)
    if blind:  # B0: the policy does not know where the object is
        kp = skill.keyposes(env.obj, skill.demo_obj_xy, skill.demo_obj_yaw, skill.demo_goal_xy)
    else:
        kp = skill.keyposes(env.obj, obj_xy, obj_yaw, goal_xy)
    steps = densify(kp, obs.tcp, obs.jaw_yaw, max_step=skill.carry_speed / 10)
    traj = dict(cloud=[], tcp=[], jaw_yaw=[], jaw=[], act_tcp=[], act_yaw=[], act_close=[]) if record else None
    for tcp_t, yaw_t, close_t in steps:
        if record:
            traj["cloud"].append(obs.cloud); traj["tcp"].append(obs.tcp)
            traj["jaw_yaw"].append(obs.jaw_yaw); traj["jaw"].append(obs.jaw)
            traj["act_tcp"].append(tcp_t); traj["act_yaw"].append(yaw_t); traj["act_close"].append(close_t)
        obs = env.step(tcp_t, yaw_t, close_t, observe=record)
        if obs is None:
            obs = _light_obs(env, yaw_t)
        if frames is not None:
            frames.append(env.render_rgb())
    for _ in range(5):                       # let it settle before judging
        env.step(steps[-1][0], steps[-1][1], 0.0, observe=False)
    res = env.success()
    if record:
        traj = {k: np.asarray(v, np.float32) for k, v in traj.items()}
    return res, traj


class _L:  # minimal obs when we don't need the cloud
    pass


def _light_obs(env, yaw):
    o = _L(); o.tcp = env.tcp(); o.jaw_yaw = yaw; o.jaw = env.jaw(); o.cloud = None
    return o


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obj", default="cardbox")
    ap.add_argument("--mode", default="b1", choices=["b0", "b1"])
    ap.add_argument("--skill", default=None, help="skill json from source_demo.py (default: oracle)")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", default=None)
    a = ap.parse_args()
    skill = Skill(**json.loads(Path(a.skill).read_text())) if a.skill else Skill()
    env = PickPlaceEnv(a.obj, seed=a.seed)
    rng = np.random.default_rng(a.seed)
    k, fails = 0, {}
    for i, (o, yaw, g) in enumerate(placements(rng, a.n)):
        frames = [] if (a.video and i == 0) else None
        r, _ = execute(env, skill, o, yaw, g, frames=frames, blind=(a.mode == "b0"))
        k += r["success"]
        if not r["success"]:
            why = "not_lifted" if not r["lifted"] else ("off_goal" if r["xy_err"] >= 0.03 else "other")
            fails[why] = fails.get(why, 0) + 1
        if frames:
            import imageio.v2 as iio
            iio.mimsave(a.video, frames, fps=10)
    p, lo, hi = wilson(k, a.n)
    print(json.dumps(dict(obj=a.obj, mode=a.mode, skill=skill.name, n=a.n, success=p,
                          ci95=[round(lo, 3), round(hi, 3)], failures=fails)))


if __name__ == "__main__":
    main()
