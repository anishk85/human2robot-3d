# Setup

## Every session

```bash
cd "~/Mpc Control For Robotic Manipulation"
source activate.sh
```

Prints `env: mpc | python: 3.11.x | ROS masked`.

**Do not skip `activate.sh`.** Your `.bashrc` sources ROS 2 Humble, which exports a
global `PYTHONPATH` containing a Pinocchio built against numpy 1.x. Under numpy 2
that import segfaults, and it shadows conda even when the env is active.
`activate.sh` clears it. Inside that shell you have no ROS 2 — intentional.
For hardware work later, use a separate terminal.

## What's installed

| | version | role |
|---|---|---|
| Pinocchio | 4.1.0 | kinematics + dynamics — the model MPC optimises over |
| MuJoCo | 3.14.0 | simulator — the plant |
| CasADi | 3.7.2 | symbolic OCP (later) |
| numpy | 2.4.6 | |

Recreate from scratch:

```bash
conda create -y -n mpc -c conda-forge python=3.11 \
    pinocchio casadi numpy scipy matplotlib pyyaml
conda activate mpc && unset PYTHONPATH && pip install mujoco
```

## Model files

`assets/robots/ur5e/` from [mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie)
(Apache-2.0), sparse-checked-out.

- `ur5e.xml` — arm alone; use for model/dynamics work
- `scene.xml` — arm + floor + light; use for simulation/rendering
- `assets/` — collision and visual meshes

**One file feeds both engines**: `pin.buildModelFromMJCF()` and
`mujoco.MjModel.from_xml_path()` read the same XML. Masses and inertias are
identical by construction, so the Pinocchio↔MuJoCo cross-validation test
(step 1.6) checks the *algorithms*, not XML transcription. Any model mismatch
we study later is introduced deliberately.

## Machine

16 cores · AMD Radeon gfx1103 (integrated) · **no CUDA**.

Consequence for the SOTA stage: GPU-parallel MPPI via JAX/MJX assumes CUDA.
Plan for CPU-parallel MPPI across 16 cores, or a lab machine with an NVIDIA GPU.
Decide before week 10, not during it.

## Known gaps

- `dq_max` and `tau_max` load as `inf` — the MJCF carries no actuator limits.
  Must come from the UR5e datasheet before any constraint-aware control.
- `ee_frame` in `config/ur5e.yaml` is provisional.
