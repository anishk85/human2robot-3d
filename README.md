# Cross-Embodiment Gap: Bare-Hand Demonstrations to Robot-Executable 3D

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-ee4c2c.svg)](https://pytorch.org/)
[![UR5e Compatible](https://img.shields.io/badge/Robot-UR5e-orange.svg)](https://www.universal-robots.com/)
[![IIT Mandi](https://img.shields.io/badge/IIT%20Mandi-AR--522%20%7C%20AR--511-red.svg)](https://www.iitmandi.ac.in/)

Translating monocular and multi-view video of human hands into the standard 3D action representation required by robot manipulation policies: **TCP position, 6D rotation, gripper aperture, grasp flag, and local point cloud**.

Operates entirely with **standard RGB cameras and bare hands** — no data gloves, wearable tracking rigs, or optical markers.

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
├── stage2/                     # 3D Diffusion Policy (DP3) & Imitation Learning
│   ├── requirements.txt        # Policy training dependencies
│   ├── README.md               # Architecture & empirical benchmark guide
│   ├── data/synth/             # Procedural demonstration episodes
│   ├── checkpoints/            # Trained policy weights (.pt)
│   └── src/
│       ├── dataset.py          # Canonical TCP-frame loader with action chunking
│       ├── synth_episodes.py   # Procedural episode generator
│       ├── train.py            # DP3 training engine with AMP FP16
│       ├── eval_policy.py      # Scientific benchmark vs Constant Predictor control
│       ├── sim_rollout.py      # Closed-loop MuJoCo rollout with Pinocchio IK
│       └── models/             # PointNet++ local encoder, 1D U-Net, LinearNormalizer, DP3Policy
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

### Stage 2: 3D Policy Training (DP3)

Train the 3D diffusion policy on canonical TCP-frame point clouds and proprioception:

```bash
# 1. Generate benchmark pick-and-place demonstration episodes:
python3 stage2/src/synth_episodes.py --n 64 --out stage2/data/synth

# 2. Train DP3 on local RTX 2050 (AMP FP16, peak VRAM ~785 MB):
python3 stage2/src/train.py --data-dir stage2/data/synth --batch-size 32 --epochs 50

# 3. Evaluate against the scientific Constant Predictor control baseline:
python3 stage2/src/eval_policy.py --checkpoint stage2/checkpoints/best_checkpoint.pt

# 4. Run closed-loop MuJoCo simulation rollout with Pinocchio IK:
python3 stage2/src/sim_rollout.py --checkpoint stage2/checkpoints/best_checkpoint.pt
```

---

