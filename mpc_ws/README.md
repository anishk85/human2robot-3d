# MPC for Robotic Manipulation

Course project · AR-523 Robot Manipulators + AR-521 Control of Robotic Systems · IIT Mandi
Anish Kumar (B24331) · Group 02 · Guided by Dr. Deepak Raina, Dr. Narendra Dhar

Building up from joint PID → computed torque → linear MPC → nonlinear MPC on a
UR5e, benchmarked on one fixed task suite, with the dynamics actually in the loop.

## Layout

```
├── activate.sh            source this first, every session
├── SETUP.md               environment, why activate.sh exists, known gaps
│
├── config/                one YAML per robot — the single source of truth
│   └── ur5e.yaml
├── robots/                model files (MJCF + meshes), read by BOTH engines
│   └── ur5e/
├── src/                   the project
│   ├── robot_model.py     Pinocchio — the model (FK, Jacobians, dynamics)
│   ├── ik.py              inverse kinematics (damped least squares)
│   ├── trajectory.py      q(t), dq(t), ddq(t) + feasibility checks
│   └── plant.py           MuJoCo — the plant (stepping, contacts)
├── tests/
│   ├── test_kinematics.py FK: Pinocchio ↔ MuJoCo
│   ├── test_jacobian.py   J: finite differences, MuJoCo, frame conventions
│   ├── test_dynamics.py   M, C, g: 6 independent checks
│   ├── test_ik.py         IK: reachability, branches, limits, failure cases
│   ├── compare_ik.py      vs dm_control / mink / MuJoCo-native
│   ├── test_trajectory.py 8 checks incl. torque feasibility
│   └── compare_trajectory.py  vs roboticstoolbox / scipy / ruckig
├── scripts/
│   ├── make_torque_model.py  position actuators -> torque actuators
│   ├── view.py               MeshCat viewer with frame triads
│   ├── render.py             offscreen MuJoCo stills
│   ├── demo_gravity.py       Pinocchio drives, MuJoCo executes
│   ├── demo_servo.py         Cartesian impedance via Jᵀ
│   ├── demo_ik.py            IK targets, convergence, manipulability
│   ├── demo_trajectory.py    profiles + Cartesian circle
│   └── make_*_sheet.py       -> docs/*.pdf one-pagers
├── data/                  logged runs (CSV), gitignored
│
├── docs/
│   └── project_plan.md    staged plan, task suite, literature anchors
│
└── presentation/          slides — fully separate, own toolchain
    ├── build_deck.py      regenerates the deck
    ├── make_art.py        ribbon line-art
    ├── make_eq.py         equation PNGs
    ├── assets/            deck images
    ├── source_media/      originals (rover photo, mppi.mp4)
    └── archive/           superseded deck versions
```

**The two halves use different Python.** `src/` runs in the conda env `mpc`
(Pinocchio, MuJoCo, CasADi). `presentation/` runs on system python3
(python-pptx, matplotlib). They share nothing — keep it that way.

## Run

```bash
source activate.sh
python src/robot_model.py          # dump the UR5e model
python scripts/view.py --sweep 2   # visualise; open http://127.0.0.1:7000/static/
python tests/test_kinematics.py    # Pinocchio vs MuJoCo FK
python tests/test_jacobian.py      # J, three independent checks
python scripts/demo_gravity.py     # gravity comp  -> data/renders/
python scripts/demo_servo.py       # Cartesian servo -> data/renders/
python tests/test_dynamics.py      # M, C, g
python tests/test_ik.py            # inverse kinematics
python scripts/demo_ik.py          # IK demo -> data/renders/
python tests/test_trajectory.py    # trajectory generation
python tests/compare_trajectory.py # vs roboticstoolbox / scipy / ruckig
python scripts/demo_trajectory.py  # profiles + circle -> data/renders/
```

One-pagers in `docs/`: `dynamics_model.pdf`, `inverse_kinematics.pdf`,
`trajectory_generation.pdf` — each regenerated from live model data by its
`scripts/make_*_sheet.py`.

```bash
cd presentation
/usr/bin/python3 build_deck.py     # rebuild slides (NO_VIDEO=1 for the no-video copy)
```

## Where things stand

- [x] Environment: Pinocchio 4.1 · MuJoCo 3.14 · CasADi 3.7
- [x] UR5e loads in both engines from one MJCF
- [x] Torque-controlled plant (menagerie ships position actuators — see `scripts/make_torque_model.py`)
- [x] `ee_frame` = `attachment_site`; `tau_max` / `dq_max` in config
- [x] MeshCat viewer with frame triads (`scripts/view.py`)
- [x] **FK + Pinocchio↔MuJoCo cross-validation passing at 1e-15**
- [x] **Jacobians** — validated vs finite differences and MuJoCo (1e-15)
- [x] Gravity compensation: Pinocchio drives, MuJoCo executes, 0.00° drift open-loop
- [x] Cartesian impedance baseline (τ = Jᵀf + g), 269 mm → 0 mm
- [x] **M(q), C(q,q̇)q̇, RNEA, ABA** — 6 checks incl. MuJoCo agreement at 1e-15
- [x] **Inverse kinematics** — damped least squares, 60/60 reachable poses
      (benchmarked vs dm_control, mink, and a MuJoCo-native solver)
- [x] **Trajectory generation** — quintic / cubic / trapezoidal / spline /
      Cartesian paths, with torque-feasibility checking
      (quintic matches `roboticstoolbox.jtraj` to 5e-15; trapezoid vs `ruckig`)
- [ ] Motion planning
- [ ] Computed-torque baseline
- [ ] Task suite + metric logger
- [ ] MPC
