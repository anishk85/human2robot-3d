# Cross-Embodiment Gap: Bare-Hand Demonstrations to Robot-Executable 3D

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-ee4c2c.svg)](https://pytorch.org/)
[![UR5e Compatible](https://img.shields.io/badge/Robot-UR5e-orange.svg)](https://www.universal-robots.com/)
[![IIT Mandi](https://img.shields.io/badge/IIT%20Mandi-AR--522%20%7C%20AR--511-red.svg)](https://www.iitmandi.ac.in/)

Translating monocular and multi-view video of human hands into the standard 3D action representation required by robot manipulation policies: **TCP position, 6D rotation, gripper aperture, grasp flag, and local point cloud**.

Operates entirely with **standard RGB cameras and bare hands** — no data gloves, wearable tracking rigs, or optical markers.

<table>
<tr>
<td align="center"><img src="stage2/docs/media/cardbox_interp_success.gif" width="360"><br><sub>A DP3 policy trained from <b>one bare-hand video</b> places the box on the green goal at a placement it has never seen.</sub></td>
<td align="center"><img src="stage2/docs/media/cardbox_extrap_failure.gif" width="360"><br><sub>Open problem: with the box in the held-out outer ring of the table, the same policy pushes it instead of grasping it.</sub></td>
</tr>
</table>

---

## Project Status (15 Nov 2026)

| Stage | What it does | Status |
|---|---|---|
| **Stage 1:** perception | Bare-hand video → metric virtual TCP trajectory (position, rotation, aperture, grasp) | ✅ Done. Benchmarked on HO-Cap and HO-3D ([results](#key-benchmark-findings)). |
| **Robot feasibility** | UR5e IK and MPC tracking of the extracted trajectories | ✅ Done. 82.4% full 6-DoF feasible. |
| **Stage 2:** policy learning | One human video per object → closed-loop UR5e pick-and-place policy in MuJoCo | 🟡 Pipeline done; results for all four objects in (**52–96%** at unseen placements inside the training region, **4–26%** outside it). Fixing the outside-region gap is next. See [Stage 2](#stage-2-from-one-human-video-to-a-closed-loop-policy). |

---

## Core Organizing Principle

> **Networks give shape, geometry gives placement.**

Regressing absolute 3D placement from a single monocular neural network head introduces severe depth-scale ambiguities and camera-frame drift. Instead, our pipeline decouples the two:
1. **Geometry anchors position:** Multi-view triangulation and PnP solve metric placement without scale priors.
2. **Vision transformers determine shape:** Pretrained hand foundation models (WiLoR ViT) provide high-fidelity MANO joint topologies.
3. **Kabsch rigid alignment:** Optimally aligns the high-dimensional hand mesh to triangulated 3D points.

---

## Pipeline Overview

```
                          [ Synchronized Multi-View Video ]
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 ▼                                               ▼
     [ WiLoR YOLO Detector ]                          [ Multi-View Geometry ]
     2D keypoints per view                            Triangulated 3D landmarks
                 │                                               │
                 ▼                                               │
        [ WiLoR ViT (MANO) ]                                     │
     Metric hand mesh & shape                                    │
                 │                                               │
                 └───────────────────────┬───────────────────────┘
                                         ▼
                             [ Kabsch Rigid Alignment ]
                             Metric 3D hand placement
                                         │
                                         ▼
                            [ Virtual TCP Construction ]
                  TCP Position (m) | 6D Rotation | Aperture | Grasp
                                         │
                                         ▼
                           [ Robot Kinematics & MPC ]
                    UR5e IK feasibility & trajectory tracking
```

---

## Key Benchmark Findings

All components are measured against ground-truth benchmarks (**HO-Cap** and **HO-3D**) rather than subjective qualitative rollouts:

| Metric / Evaluation | Measurement | Benchmark / Context |
|---|---|---|
| **Hand Reconstruction (Clean)** | **7.2 mm** PA-MPJPE | Evaluated on unseen HO-Cap multi-camera dataset |
| **Training Contamination** | **3.6× inflation** | HO-3D is inside WiLoR/HaMeR training sets (2.0 mm vs 7.2 mm on clean data) |
| **Monocular Metric Depth** | **11.6 mm** ADD-S | Depth Anything 3 (DA3) statistically ties hardware depth sensors (11.7 mm) |
| **Virtual TCP Position** | **11.0 mm** | Measured against ground-truth manipulation targets |
| **Virtual TCP Orientation** | **9.2°** rotation error | Reduced from 24.4° using slant-crop geometric correction |
| **UR5e IK Feasibility** | **82.4%** full 6-DoF | 96.5% feasible in position-only constraint (Pinocchio + MuJoCo) |

---

## Stage 2: From One Human Video to a Closed-Loop Policy

![Stage 2 pipeline](stage2/docs/oc_pipeline.svg)

Each bare-hand video becomes an **object-relative skill**. The skill is retargeted to random object and goal placements in MuJoCo, and only demos that physically succeed are kept: 200 / 200 per video. These train a **DP3 policy** that sees the object and goal in a rendered point cloud and gets no robot-state input. Full details: [stage2/README.md](stage2/README.md).

**Closed-loop results.** One DP3 policy per object, 50 fresh placements per set, physical success, 95% Wilson interval, one training seed. On every object, B0 (replay the human motion where it happened) scores 0% [0, 7] and B1 (retarget the skill to the *true* object pose, open-loop) scores 100% [93, 100].

| Object | DP3: unseen placements, training region | DP3: held-out outer ring | DP3 with point cloud zeroed |
|---|---|---|---|
| flask | **96%** [87, 99] | 24% [14, 37] | 0% |
| whitebox | **76%** [63, 86] | 14% [7, 26] | 0% |
| cardbox | **60%** [46, 72] | 10% [4, 21] | 0% |
| cardbox + translation augmentation | 58% [44, 71] | **26%** [16, 40] | 0% |
| can | **52%** [39, 65] | 4% [1, 14] | 0% |

- **The learned policies rely on what they see:** blanking the cloud drops every one to 0%.
- **Inside the training region they work to varying degrees,** well above the scene-blind baseline but below B1, which is given the true object pose.
- **They extrapolate poorly** to unseen parts of the table (4–26%). A translation augmentation helped cardbox (10% → 26%) and is the only fix tried so far.

> The first Stage 2 attempt (random-noise clouds in simulation, a hand-only observation, a leaked grasp target) was audited and superseded. Its numbers should not be cited. See the [audit](stage2/README.md#audit-of-the-earlier-stage-2-attempt-superseded).

---

## Repository Structure

```
├── environment.yml             # Conda environment definition (cegap)
├── stage1/                     # Perception front-end (video -> virtual TCP)
│   ├── config.yaml             # Perception hyperparameters & backend switches
│   ├── requirements.txt        # Python package dependencies
│   ├── src/                    # Flat, interconnected perception modules
│   │   ├── pipeline.py         # Full two-pass demonstration processor
│   │   ├── wilor_full.py       # WiLoR ViT inference & left/right hand mirroring
│   │   ├── multiview.py        # Camera calibration, triangulation & epipolar guard
│   │   ├── tcp.py              # Virtual TCP frame, aperture, pinch & curl logic
│   │   ├── tcp_frames.py       # Coordinate frame transformations & scoring
│   │   ├── da3_depth.py        # Depth Anything 3 metric depth extraction
│   │   ├── pnp_pose.py         # Perspective-n-Point metric camera placement
│   │   ├── object_pose.py      # Tabletop 6D object pose fitting
│   │   ├── mano_convert.py     # MANO model pickle to native numpy (.npz) converter
│   │   └── viz_rerun.py        # 3D interactive inspection via Rerun SDK
├── stage2/                     # Few-demo policy learning (object-centric, see stage2/README.md)
│   ├── README.md               # Pipeline, results, and the audit of the earlier stage2 code
│   ├── docs/oc_pipeline.svg    # Pipeline diagram
│   ├── docs/media/             # Rollout GIFs used in the READMEs
│   ├── src/oc/                 # CURRENT pipeline: one human video -> closed-loop robot policy
│   │   ├── source_demo.py      # Object-relative skill from a Stage-1 hand track
│   │   ├── env.py              # MuJoCo UR5e pick-place, rendered depth clouds, physical success
│   │   ├── replay.py           # B0 placement-blind / B1 object-relative replay baselines
│   │   ├── generate.py         # Sim-verified synthetic demos from one skill
│   │   ├── policy.py, train.py # DP3 (simple encoder, no robot state), shift augmentation, closed-loop ckpt selection
│   │   └── evaluate.py         # Closed-loop eval, Wilson 95% CIs, interp/extrap sets
│   ├── src/*.py, src/models/   # SUPERSEDED first attempt (kept for reference; see audit)
│   └── tests/                  # test_oc_env.py, test_oc_policy.py
├── robot/                      # UR5e feasibility analysis
│   ├── activate.sh             # Robot environment activation (mpc)
│   ├── feasibility_study.py    # Multi-demo inverse kinematics feasibility tester
│   ├── orientation_budget.py   # Analysis of required tool roll/pitch/yaw angles
│   ├── config/                 # Robot configurations (UR5e) and collision scenes
│   └── src/                    # Pinocchio IK, collision checking, and planning
├── mpc_ws/                     # Model Predictive Control workspace for UR5e
│   ├── src/                    # MPC trajectory generation, collision avoidance, QP solvers
│   ├── scripts/                # Execution & retargeting verification scripts
│   └── tests/                  # MPC unit & dynamics test suite
├── markers/                    # Printable ChArUco and ArUco metric calibration targets
│   ├── make_markers.py         # Target generator script (with millimeter scale ruler)
│   └── aruco_targets_A4.pdf    # Production-ready printable calibration sheets
├── experiments/                # 13 empirical studies with evidence & figures
│   ├── 01_hand_pose_backends/  # WiLoR vs HaMeR vs MediaPipe
│   ├── 02_virtual_tcp/         # Frame definitions and grasp metrics
│   ├── 03_rotation_fix/        # Crop-correction and orientation error floor
│   ├── 04_contamination/      # HO-3D vs HO-Cap data leakage breakdown
│   ├── 05_multiview/           # Multi-view triangulation & epipolar association
│   ├── 06_monocular_depth/     # DA3 vs hardware depth sensors
│   ├── 07_object_6d_fit/       # Tabletop object pose recovery
│   ├── 09_phantom_swap/        # Video inpainting for embodiment transfer
│   ├── 10_self_correcting/     # Shared tracker bias cancellation study
│   ├── 11_own_recordings/      # Metric scale validation from scene tags
│   ├── 12_stage2_bakeoff/      # Action representation comparative study
│   └── 13_robot_feasibility/   # UR5e joint limit and kinematic reachability
└── docs/                       # Project presentation slides and supplemental material
```

---

## Installation & Setup

### 1. Perception Environment

We recommend creating the conda environment using the provided environment file:

```bash
# Clone the repository
git clone https://github.com/anishk85/human2robot-3d.git
cd human2robot-3d

# Create perception environment
conda env create -f environment.yml
conda activate cegap

# Install PyTorch matching your machine's CUDA driver (e.g. CUDA 12.4 / 12.6):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### 2. MANO Model Setup (Required for WiLoR Hand Mesh)

Due to licensing restrictions, MANO parameters cannot be redistributed.

1. Register and download `mano_v1_2.zip` from [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de).
2. Extract `MANO_RIGHT.pkl` and `MANO_LEFT.pkl`.
3. Convert the Python 2 pickle into clean, native `.npz` files (no `chumpy` dependency needed):

```bash
python3 stage1/src/mano_convert.py /path/to/MANO_RIGHT.pkl
python3 stage1/src/mano_convert.py /path/to/MANO_LEFT.pkl
```

---

## Quickstart

### Camera Calibration

Print the calibration board from `markers/aruco_targets_A4.pdf` (verify the 100 mm ruler with a physical scale). Run camera calibration across collected calibration frames:

```bash
python3 stage1/src/charuco_calib.py --images path/to/calib_frames/
```

### Processing a Bare-Hand Demonstration

Run the monocular / multi-view perception pipeline on demonstration footage:

```bash
# Process video into virtual TCP trajectory + point cloud
python3 stage1/src/pipeline.py path/to/demo_video.mp4 --max-frames 300

# Visualize 3D reconstruction interactively in Rerun:
python3 stage1/src/viz_rerun.py stage1/data/out/demo_video/stage1.npz --video path/to/demo_video.mp4
```

### Robot Inverse Kinematics Feasibility

Test whether the extracted demonstration trajectory is kinematically executable on a UR5e manipulator:

```bash
python3 robot/feasibility_study.py
```

### Stage 2 Policy Training

Uses the repo `.venv` (torch 2.6 cu124, mujoco 3.16, pinocchio 4.1). Times are for an RTX 2050 (4 GB).

```bash
cd stage2/src && export MUJOCO_GL=egl
python -m oc.source_demo                                   # 4 hand tracks -> 4 skills
python -m oc.replay --obj cardbox --mode b1 --skill ../data/oc/skills/cardbox.json --n 30
python -m oc.generate --n 200 --workers 12                 # 200 verified demos per video, 2-5 min
python -m oc.train --obj cardbox --steps 30000 --val-every 5000              # DP3, ~2M params, ~1 h
python -m oc.evaluate --obj cardbox --ckpt ../checkpoints_oc/<run>/best.pt --ablations --video   # ~20 min
```

Tests (from the repo root; the env var keeps ROS Humble's pytest plugins from loading):

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl python -m pytest stage2/tests/test_oc_env.py stage2/tests/test_oc_policy.py -q
```

---

