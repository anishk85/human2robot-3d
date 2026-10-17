"""
The plant — MuJoCo. What actually happens when you apply a torque.

Kept deliberately separate from robot_model.py (the controller's belief).
Nothing in this file imports Pinocchio; nothing in robot_model.py imports MuJoCo.
They meet only through tau going in and (q, dq) coming out.
"""
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Plant:
    model: mujoco.MjModel
    data: mujoco.MjData
    cfg: dict

    @property
    def nq(self) -> int:
        return self.model.nq

    @property
    def nu(self) -> int:
        return self.model.nu

    # -- state ---------------------------------------------------------------
    @property
    def q(self) -> np.ndarray:
        return self.data.qpos.copy()

    @property
    def dq(self) -> np.ndarray:
        return self.data.qvel.copy()

    def set_state(self, q: np.ndarray, dq: np.ndarray | None = None) -> None:
        self.data.qpos[:] = q
        self.data.qvel[:] = 0.0 if dq is None else dq
        mujoco.mj_forward(self.model, self.data)

    # -- stepping ------------------------------------------------------------
    def step(self, tau: np.ndarray) -> None:
        """Apply joint torques for one sim_dt. ctrl IS torque (see make_torque_model)."""
        self.data.ctrl[:] = tau
        mujoco.mj_step(self.model, self.data)

    def site_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """(position, 3x3 rotation) of a site, in world coordinates."""
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
        if sid < 0:
            raise ValueError(f"no site named {name!r}")
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[sid].copy(), self.data.site_xmat[sid].reshape(3, 3).copy()


def load(config_name: str = "ur5e", scene: bool = False,
         payload: float = 0.0, friction: float = 0.0,
         damping: float = 0.0, inertia_error: float = 0.0,
         seed: int = 0) -> Plant:
    """
    Load the plant.

    MODEL MISMATCH
    The arguments below make the PLANT differ from the model Pinocchio holds.
    Until one of them is non-zero, plant and model are identical and computed
    torque cancels the dynamics exactly — tracking error is ~1e-5 m and every
    controller that uses the model looks perfect. That is a validation result,
    not a benchmark: it proves the wiring is right and nothing about control.

    Each knob corresponds to something that actually bit the rover arm:

      payload        kg added at the flange. Unknown mass is the commonest
                     mismatch in practice, and it enters BOTH g(q) and M(q).
      friction       Coulomb friction, N.m per joint. The reason an arm has
                     steady-state error that no feedforward term removes.
      damping        viscous friction, N.m.s/rad.
      inertia_error  fractional perturbation of every link mass, +/- this
                     amount, deterministic in `seed`. URDF inertias are
                     typically 10-30 % off.

    scene=True adds floor and lighting (for rendering).
    """
    cfg = yaml.safe_load((ROOT / "config" / f"{config_name}.yaml").read_text())
    path = ROOT / cfg["scene" if scene else "model"]
    model = mujoco.MjModel.from_xml_path(str(path))
    model.opt.timestep = cfg["rates"]["sim_dt"]

    if payload:
        # Attach to the last body. Mass enters gravity AND inertia, which is
        # why a payload degrades tracking even at constant speed.
        last = model.nbody - 1
        model.body_mass[last] += payload

    if inertia_error:
        rng = np.random.default_rng(seed)
        scale = 1.0 + rng.uniform(-inertia_error, inertia_error, model.nbody)
        scale[0] = 1.0                      # world body
        model.body_mass[:] *= scale
        model.body_inertia[:] *= scale[:, None]

    if friction:
        model.dof_frictionloss[:] = friction
    if damping:
        model.dof_damping[:] = damping

    return Plant(model, mujoco.MjData(model), cfg)
