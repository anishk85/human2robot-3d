# Side-by-Side Model Benchmark Report

**Dataset**: `stage1_hand_pose_dataset_20261026` (Total evaluation samples: 1247, Split Mode: `val`)  
**Hardware Device**: NVIDIA GeForce RTX 2050 Mobile (CUDA 12.4, AMP FP16)  
**Evaluation Date**: 2026-11-10 18:57:23 UTC

| Model / Baseline | Position RMSE (mm) | Rotation Error (deg) | Aperture MAE | Latency (ms/chunk) | Inference FPS | Peak VRAM (MB) | Architecture Description |
|---|---|---|---|---|---|---|---|
| **Constant Predictor (H=16)** | **37.77 mm** | 11.22° | 0.083 | 0.01 ms | 160000.0 | 0.0 MB | Scientific Baseline (H=16 Mean) |
| **Constant Predictor (H=8)** | **21.30 mm** | 8.07° | 0.057 | 0.01 ms | 80000.0 | 0.0 MB | Scientific Baseline (H=8 Mean) |
| **Damped Kinematic Prior (H=8)** | **16.43 mm** | 8.07° | 0.057 | 0.02 ms | 40000.0 | 0.0 MB | Extrapolated Velocity Prior (gamma=0.88) |
| **Residual DP3 Policy** | **19.20 mm** | 10.27° | 0.075 | 48.87 ms | 163.7 | 63.1 MB | PointNet++ + 1D Temporal U-Net (10 DDIM steps) |
| **Direct Residual MLP** | **16.33 mm** | 8.06° | 0.060 | 32.38 ms | 247.1 | 55.7 MB | PointNet++ + Pre-LayerNorm Residual Highway (1-step forward) |
| **Action Chunking with Transformers (ACT)** | **16.36 mm** | 8.11° | 0.058 | 33.95 ms | 235.6 | 109.0 MB | PointNet++ + Transformer CVAE (latent z in R^32, chunk queries) |
| **Conditional Flow Matching (CFM)** | **18.34 mm** | 9.93° | 0.064 | 36.10 ms | 221.6 | 63.1 MB | PointNet++ + 1D U-Net (Optimal Transport, 2-step Euler solver) |

## Key Observations & Comparative Findings
1. **Kinematic Prior & Baseline Controls**:
   - Constant Predictor ($H=16$): 37.77 mm Pos RMSE.
   - Constant Predictor ($H=8$): 21.30 mm Pos RMSE.
   - Damped Kinematic Prior ($H=8$, $\gamma=0.88$): 16.43 mm Pos RMSE.
2. **Generative Modeling vs Direct Regression**:
   - ACT models demonstration multimodal styles through the latent bottleneck $z \in \mathbb{R}^{32}$.
   - CFM with Optimal Transport straight-line probability paths enables reliable 2-step Euler solving, cutting inference latency compared to 10-step DDIM diffusion.
   - Direct Residual MLP leverages unimodal residual highway dynamics to predict actions in a single forward pass with minimal compute.
