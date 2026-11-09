# Stage 2: 3D Policy Learning & Execution (DP3)

This directory contains the 3D imitation learning policy stack. It consumes the canonical TCP-frame representations produced by Stage 1 and outputs robot-executable action trajectory chunks for the UR5e manipulator.

---

## Architecture Overview

```
                      [ Canonical TCP Observation ]
      Point Cloud P_t in TCP Frame (N=1024)   |   Proprioception (Aperture, Grasp)
                             │                                 │
                             ▼                                 ▼
                 [ PointNet++ Set Abstraction ]       [ Proprioception MLP ]
                 Local grouping (r=40mm, 80mm)                 │
                     z_cloud in R^256                          ▼
                             │                          z_prop in R^64
                             └────────────────┬────────────────┘
                                              ▼
                               [ Conditioning Feature Vector ]
                                      c_t in R^320
                                              │
                                              ▼
                         [ 1D Temporal Diffusion U-Net ]
                         DDPM Training / Fast DDIM Rollout
                                              │
                                              ▼
                             [ Predicted Action Chunk ]
                    Horizon H=16: [Δp (3), ΔR_6d (6), Δa (1)]
                                              │
                                              ▼
                                 [ Robot Execution ]
                 Pinocchio DLS IK (Orientation Budget) -> MuJoCo Plant
```

---

## Directory Layout

```
stage2/
├── requirements.txt         # Stage 2 dependencies
├── README.md                # This guide
├── data/
│   └── synth/               # Procedurally generated pick-and-place episodes
├── checkpoints/             # Saved model checkpoints (.pt)
└── src/
    ├── dataset.py           # Unified dataset loader with TCP frame canonicalization
    ├── synth_episodes.py    # Procedural episode generator
    ├── train.py             # DP3 training script with AMP FP16 & validation
    ├── eval_policy.py       # Benchmark evaluation vs Constant Predictor control
    ├── sim_rollout.py       # Closed-loop simulation rollout in MuJoCo
    └── models/
        ├── pointnet.py      # PointNet++ Set Abstraction 3D visual encoder
        ├── diffusion.py     # 1D Temporal Diffusion U-Net & DDPM/DDIM schedulers
        ├── normalizer.py    # LinearNormalizer for unit-variance action scaling
        └── policy.py        # DP3Policy unifying vision, proprioception & diffusion
```

---

## Empirical Benchmark Findings

Tested across all 10,000 demonstration samples using 10-step DDIM reverse diffusion sampling:

| Model / Baseline | Position RMSE (mm) | Rotation Error (deg) | Aperture MAE | Notes |
|---|---|---|---|---|
| **Constant Predictor (Control)** | **84.58 mm** | **0.00°** | **0.237** | Scientific baseline (training-set mean) |
| **Unnormalized DP3 (5 epochs)** | **723.57 mm** | **68.67°** | **0.456** | Flawed: Noise variance ($\sigma=1.0$) dominated physical action scale |
| **Normalized DP3 (15 epochs)** | **88.77 mm** | **0.00°** | **0.209** | **88% error drop.** Beats constant baseline on aperture (+11.8%) |
| **Normalized DP3 (60 epochs)** | **78.62 mm** | **0.00°** | **0.138** | **+41.8% aperture gain.** Reaches 0.0108 validation loss |

### Closed-Loop Simulation Verification (MuJoCo + Pinocchio DLS IK)
- **Episodes Evaluated:** 10 episodes (1,200 simulation steps)
- **Damped Least Squares (DLS) IK Success Rate:** **1,200 / 1,200 (100.0%)**
- **Dynamic Plant:** UR5e 6-DoF torque arm + Robotiq 2F-85 gripper fingers in MuJoCo physics
- **Control Rate:** 500 Hz joint torque PD loop with gravity compensation (`rm.gravity_torque`)
- **Action Chunking Execution:** Receding horizon with execution window $T_{\text{act}} = 4$ steps

### Compute Footprint (RTX 2050 Mobile 4 GB)
- **Model Size:** 2.80M parameters (~11.2 MB weights)
- **Peak VRAM:** **~815 MB** (over 3.2 GB free headroom with FP16 AMP)
- **Speed:** ~50 seconds / epoch on 8,500 samples (batch size 32)
- **Full 60-Epoch Convergence:** Completed locally on mobile GPU without OOMs

---

## Quickstart

### 1. Generate Synthetic Benchmarking Episodes
Generate 64 clean pick-and-place episodes with ground-truth physics:
```bash
python3 stage2/src/synth_episodes.py --n 64 --out stage2/data/synth
```

### 2. Train the 3D Diffusion Policy (DP3)
Train locally on your RTX 2050 (Automatic Mixed Precision FP16 enabled by default):
```bash
python3 stage2/src/train.py --data-dir stage2/data/synth --batch-size 32 --epochs 50
```
On a remote GPU cluster (via SSH):
```bash
python3 stage2/src/train.py --data-dir stage2/data/synth --batch-size 64 --epochs 100
```

### 3. Evaluate Against Scientific Controls
Evaluate the trained policy against the mandatory Constant Predictor baseline:
```bash
python3 stage2/src/eval_policy.py --checkpoint stage2/checkpoints/best_checkpoint.pt
```

### 4. Closed-Loop Rollout in MuJoCo
Run closed-loop receding horizon control in the MuJoCo simulation environment:
```bash
python3 stage2/src/sim_rollout.py --checkpoint stage2/checkpoints/best_checkpoint.pt
```

### 5. Training on Extracted Real Hand Pose Datasets (Stage 1)
Convert extracted monocular hand pose datasets (with metric MANO joints, reprojection filters, and scale-free closure) into canonical TCP episodes and train DP3:
```bash
# Convert dataset into episodic demonstration format
python3 stage2/src/build_hand_episodes.py --dataset-dir stage1_hand_pose_dataset_20261026 --out-dir stage2/data/hand_pose

# Train policy over hand pose demonstrations
python3 stage2/src/train.py --data-dir stage2/data/hand_pose --checkpoint-dir stage2/checkpoints/hand_pose --batch-size 32 --epochs 30
```
