"""Independent Empirical Verification and Stress Test Suite for ACT, CFM, and MLP.

Adversarial Challenger Verification:
1. Model loading & parameter count inspection
2. Synthetic batch shape conformance (B in [1, 4, 7, 16, 32] -> strictly (B, 8, 10))
3. Extreme input stability (zeros, large scale, tiny scale, identical points, NaNs/Infs detection)
4. Input responsiveness & sensitivity (point cloud, proprioception, velocity, residual activity)
5. 6D rotation manifold validity (Gram-Schmidt SO(3) det and orthogonality)
6. Empirical Latency & Peak VRAM benchmarking on NVIDIA GeForce RTX 2050
7. Validation set metrics replication vs stage2/side_by_side_results.md
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# Add stage2/src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dataset import RobotDemonstrationDataset, six_d_to_rot
from models.normalizer import LinearNormalizer
from models.act_policy import ACTPolicy
from models.cfm_policy import CFMPolicy
from models.mlp_policy import DirectResidualMLPPolicy
from models.policy import DP3Policy


def load_checkpoint(ckpt_path: str, model_type: str, device: torch.device):
    """Load model checkpoint and return (policy, normalizer, ckpt_dict)."""
    p = Path(ckpt_path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(p, map_location=device, weights_only=False)
    normalizer = None
    if "normalizer_mean" in ckpt and "normalizer_std" in ckpt:
        normalizer = LinearNormalizer(
            ckpt["normalizer_mean"].to(device),
            ckpt["normalizer_std"].to(device),
        ).to(device)

    cfg = ckpt.get("args", {})

    if model_type == "ACT":
        policy = ACTPolicy(
            action_dim=10,
            pred_horizon=8,
            cloud_dim=256,
            prop_dim=64,
            prop_in_dim=8,
            latent_dim=cfg.get("latent_dim", 32),
            d_model=cfg.get("d_model", 256),
            nhead=cfg.get("nhead", 4),
            normalizer=normalizer,
            use_residual=True,
        )
    elif model_type == "CFM":
        policy = CFMPolicy(
            action_dim=10,
            pred_horizon=8,
            cloud_dim=256,
            prop_dim=64,
            prop_in_dim=8,
            time_dim=128,
            normalizer=normalizer,
            use_residual=True,
        )
    elif model_type == "MLP":
        policy = DirectResidualMLPPolicy(
            action_dim=10,
            pred_horizon=8,
            cloud_dim=256,
            prop_dim=64,
            prop_in_dim=8,
            hidden_dim=cfg.get("hidden_dim", 512),
            num_blocks=cfg.get("num_blocks", 3),
            normalizer=normalizer,
            use_residual=True,
        )
    elif model_type == "DP3":
        policy = DP3Policy(
            action_dim=10,
            pred_horizon=8,
            cloud_dim=256,
            prop_dim=64,
            prop_in_dim=8,
            time_dim=128,
            normalizer=normalizer,
            use_residual=True,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    policy.load_state_dict(ckpt["model_state"])
    policy.to(device)
    policy.eval()
    return policy, normalizer, ckpt


def test_shapes_and_batching(model, predict_fn, model_name: str, device: torch.device):
    """Verify strictly (B, 8, 10) output shapes across varying batch sizes."""
    print(f"\n--- [Shape & Batching Test] {model_name} ---")
    batch_sizes = [1, 4, 7, 16, 32]
    all_passed = True

    for B in batch_sizes:
        c = torch.randn(B, 1024, 3, device=device)
        pr = torch.randn(B, 8, device=device)
        out = predict_fn(model, c, pr)

        expected_shape = (B, 8, 10)
        shape_match = (out.shape == expected_shape)
        if not shape_match:
            print(f"FAILED: B={B}, expected {expected_shape}, got {out.shape}")
            all_passed = False
        else:
            print(f"PASSED: B={B} -> Output shape: {tuple(out.shape)}")

    # Single-item vs batch consistency test (for deterministic predictions)
    # Check if sample 0 in batch of 4 is identical to sample 0 run alone
    torch.manual_seed(12345)
    c4 = torch.randn(4, 1024, 3, device=device)
    pr4 = torch.randn(4, 8, device=device)
    out_b4 = predict_fn(model, c4, pr4)
    out_b1 = predict_fn(model, c4[:1], pr4[:1])
    diff = torch.max(torch.abs(out_b4[0] - out_b1[0])).item()
    print(f"Batch vs Single-item diff (sample 0): {diff:.6e}")
    if diff > 1e-4:
        print(f"WARNING: Batch-dependent output divergence: {diff}")
    else:
        print(f"PASSED: Batch invariance verified (diff <= 1e-4)")

    return all_passed


def test_numerical_stability(model, predict_fn, model_name: str, device: torch.device):
    """Stress-test numerical stability under adversarial, extreme, and degenerate inputs."""
    print(f"\n--- [Numerical Stability & Adversarial Inputs] {model_name} ---")
    results = {}

    cases = {
        "standard_normal": (torch.randn(2, 1024, 3, device=device), torch.randn(2, 8, device=device)),
        "all_zeros": (torch.zeros(2, 1024, 3, device=device), torch.zeros(2, 8, device=device)),
        "large_magnitude_1e3": (torch.randn(2, 1024, 3, device=device) * 1e3, torch.randn(2, 8, device=device) * 1e3),
        "tiny_magnitude_1e-4": (torch.randn(2, 1024, 3, device=device) * 1e-4, torch.randn(2, 8, device=device) * 1e-4),
        "degenerate_collapsed_cloud": (torch.ones(2, 1024, 3, device=device) * 0.5, torch.randn(2, 8, device=device)),
        "single_line_cloud": (
            torch.linspace(-1, 1, 1024, device=device).unsqueeze(0).repeat(2, 1).unsqueeze(-1).repeat(1, 1, 3),
            torch.randn(2, 8, device=device),
        ),
    }

    all_passed = True
    for case_name, (c, pr) in cases.items():
        try:
            out = predict_fn(model, c, pr)
            has_nan = bool(torch.isnan(out).any().item())
            has_inf = bool(torch.isinf(out).any().item())
            norm_val = float(torch.norm(out).item())

            if has_nan or has_inf:
                print(f"FAILED {case_name}: NaN={has_nan}, Inf={has_inf}")
                all_passed = False
                results[case_name] = {"status": "FAILED", "nan": has_nan, "inf": has_inf}
            else:
                print(f"PASSED {case_name}: output norm={norm_val:.4f}, NaN=False, Inf=False")
                results[case_name] = {"status": "PASSED", "norm": norm_val}
        except Exception as e:
            print(f"EXCEPTION {case_name}: {e}")
            all_passed = False
            results[case_name] = {"status": "CRASH", "error": str(e)}

    return all_passed, results


def test_input_sensitivity_and_residuals(model, predict_fn, model_name: str, device: torch.device):
    """Verify that models are responsive to inputs and genuinely compute residuals."""
    print(f"\n--- [Input Sensitivity & Residual Activity] {model_name} ---")
    c_base = torch.randn(1, 1024, 3, device=device)
    pr_base = torch.randn(1, 8, device=device)

    # Base output
    out_base = predict_fn(model, c_base, pr_base)

    # 1. Perturb point cloud only
    c_pert = c_base + torch.randn_like(c_base) * 0.5
    out_c_pert = predict_fn(model, c_pert, pr_base)
    diff_cloud = torch.norm(out_c_pert - out_base).item()
    print(f"Sensitivity to Point Cloud perturbation: diff = {diff_cloud:.6f}")

    # 2. Perturb proprioception only (excluding velocity)
    pr_pert_state = pr_base.clone()
    pr_pert_state[0, :2] += torch.randn(2, device=device) * 0.5  # aperture or non-vel
    out_pr_pert = predict_fn(model, c_base, pr_pert_state)
    diff_prop = torch.norm(out_pr_pert - out_base).item()
    print(f"Sensitivity to Proprio state perturbation: diff = {diff_prop:.6f}")

    # 3. Perturb velocity only
    pr_pert_vel = pr_base.clone()
    pr_pert_vel[0, 2:5] += torch.tensor([0.1, -0.2, 0.15], device=device)
    out_vel_pert = predict_fn(model, c_base, pr_pert_vel)
    diff_vel = torch.norm(out_vel_pert - out_base).item()
    print(f"Sensitivity to Velocity perturbation: diff = {diff_vel:.6f}")

    # 4. Check Residual Highway Activity:
    # If policy only returns kinematic prior, out_base - kin_prior will be 0.
    v_t = pr_base[:, 2:5]
    gamma = 0.88
    kin_prior = torch.zeros_like(out_base)
    kin_prior[:, :, 3:9] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=device, dtype=out_base.dtype)
    for h in range(8):
        decay_sum = sum(gamma ** k for k in range(h + 1))
        kin_prior[:, h, :3] = v_t * decay_sum

    residual_delta = torch.norm(out_base - kin_prior).item()
    print(f"Neural Residual magnitude ||Action - KinPrior||: {residual_delta:.6f}")

    # 5. Distinct batch element diversity:
    # Check that different samples in a batch produce pairwise different outputs
    c_batch = torch.randn(8, 1024, 3, device=device)
    pr_batch = torch.randn(8, 8, device=device)
    out_batch = predict_fn(model, c_batch, pr_batch)
    pairwise_diffs = []
    for i in range(8):
        for j in range(i + 1, 8):
            d = torch.norm(out_batch[i] - out_batch[j]).item()
            pairwise_diffs.append(d)
    min_pw = min(pairwise_diffs)
    mean_pw = np.mean(pairwise_diffs)
    print(f"Batch Pairwise Diversity: min={min_pw:.6f}, mean={mean_pw:.6f}")

    is_responsive = (diff_cloud > 1e-4) and (diff_prop > 1e-4 or diff_vel > 1e-4) and (residual_delta > 1e-4) and (min_pw > 1e-4)
    print(f"Input Responsiveness Verdict: {'PASSED' if is_responsive else 'FAILED'}")
    return is_responsive, {
        "diff_cloud": diff_cloud,
        "diff_prop": diff_prop,
        "diff_vel": diff_vel,
        "residual_delta": residual_delta,
        "min_pairwise_diversity": min_pw,
    }


def test_so3_rotation_validity(model, predict_fn, model_name: str, device: torch.device):
    """Verify that 6D rotation outputs reconstruct orthogonal SO(3) rotation matrices."""
    print(f"\n--- [SO(3) Rotation Manifold Check] {model_name} ---")
    c = torch.randn(4, 1024, 3, device=device)
    pr = torch.randn(4, 8, device=device)
    out = predict_fn(model, c, pr).detach().cpu().numpy()

    rot_6d = out[:, :, 3:9]  # (4, 8, 6)
    max_det_err = 0.0
    max_ortho_err = 0.0

    for b in range(4):
        for h in range(8):
            R = six_d_to_rot(rot_6d[b, h])
            det_val = np.linalg.det(R)
            det_err = abs(det_val - 1.0)
            ortho_err = np.max(np.abs(R.T @ R - np.eye(3)))
            if det_err > max_det_err:
                max_det_err = det_err
            if ortho_err > max_ortho_err:
                max_ortho_err = ortho_err

    print(f"Max SO(3) determinant error: {max_det_err:.6e}")
    print(f"Max SO(3) orthogonality error |R^T R - I|: {max_ortho_err:.6e}")
    valid = (max_det_err < 1e-4) and (max_ortho_err < 1e-4)
    print(f"SO(3) Manifold Validity Verdict: {'PASSED' if valid else 'FAILED'}")
    return valid


def benchmark_latency_and_vram(model, predict_fn, model_name: str, device: torch.device, num_warmup: int = 10, num_timed: int = 30):
    """Rigorous empirical benchmarking of inference latency and peak VRAM allocation."""
    print(f"\n--- [Empirical Latency & VRAM Benchmarking] {model_name} ---")
    c_single = torch.randn(1, 1024, 3, device=device)
    pr_single = torch.randn(1, 8, device=device)

    # Warmup
    for _ in range(num_warmup):
        predict_fn(model, c_single, pr_single)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    # Memory Tracking: reset stats before timed loop
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        start_events = [torch.cuda.Event(enable_timing=True) for _ in range(num_timed)]
        end_events = [torch.cuda.Event(enable_timing=True) for _ in range(num_timed)]

    latencies_ms = []

    if device.type == "cuda":
        for i in range(num_timed):
            start_events[i].record()
            predict_fn(model, c_single, pr_single)
            end_events[i].record()
        torch.cuda.synchronize(device)

        for i in range(num_timed):
            latencies_ms.append(start_events[i].elapsed_time(end_events[i]))
        vram_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        vram_res_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
    else:
        for _ in range(num_timed):
            t0 = time.perf_counter()
            predict_fn(model, c_single, pr_single)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)
        vram_alloc_mb = 0.0
        vram_res_mb = 0.0

    mean_lat = float(np.mean(latencies_ms))
    p50_lat = float(np.percentile(latencies_ms, 50))
    p95_lat = float(np.percentile(latencies_ms, 95))
    p99_lat = float(np.percentile(latencies_ms, 99))
    fps = (8.0 * 1000.0) / max(mean_lat, 1e-6)

    print(f"Results for {model_name} (B=1):")
    print(f"  Mean Latency: {mean_lat:.2f} ms")
    print(f"  p50: {p50_lat:.2f} ms | p95: {p95_lat:.2f} ms | p99: {p99_lat:.2f} ms")
    print(f"  Inference FPS: {fps:.1f} steps/s")
    print(f"  Peak VRAM Allocated: {vram_alloc_mb:.2f} MB")
    print(f"  Peak VRAM Reserved: {vram_res_mb:.2f} MB")

    return {
        "mean_latency_ms": mean_lat,
        "p50_latency_ms": p50_lat,
        "p95_latency_ms": p95_lat,
        "p99_latency_ms": p99_lat,
        "fps": fps,
        "vram_alloc_mb": vram_alloc_mb,
        "vram_res_mb": vram_res_mb,
    }


def replicate_val_metrics(models_dict, data_dir: str, device: torch.device, val_split: float = 0.15):
    """Independently calculate Position RMSE, Rotation Error, and Aperture MAE on validation set."""
    print(f"\n=======================================================")
    print(f"     INDEPENDENT VALIDATION METRICS REPLICATION        ")
    print(f"=======================================================")
    full_ds = RobotDemonstrationDataset(
        data_dir=data_dir,
        pred_horizon=8,
        obs_horizon=2,
        use_residual=False,
    )
    train_ds, val_ds = full_ds.split_by_episode(val_split=val_split, seed=42)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=False)

    all_gt = []
    all_prop = []
    for b in val_loader:
        all_gt.append(b["raw_action"].numpy())
        all_prop.append(b["proprio"].numpy())
    gt = np.concatenate(all_gt, axis=0)
    proprios = np.concatenate(all_prop, axis=0)
    N_eval = len(gt)

    train_gt = np.concatenate([b["raw_action"].numpy() for b in train_loader], axis=0)
    train_mean = train_gt.mean(axis=0, keepdims=True)

    def rot_err_deg(a_6d: np.ndarray, b_6d: np.ndarray) -> float:
        Ra = six_d_to_rot(a_6d)
        Rb = six_d_to_rot(b_6d)
        R_rel = Ra.T @ Rb
        trace_val = np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0)
        return float(np.degrees(np.arccos(trace_val)))

    def eval_preds(preds: np.ndarray):
        pos_rmse_mm = float(np.mean(np.linalg.norm(preds[:, :, :3] - gt[:, :, :3], axis=-1)) * 1000.0)
        rot_errors = [
            rot_err_deg(preds[i, h, 3:9], gt[i, h, 3:9])
            for i in range(len(preds))
            for h in range(preds.shape[1])
        ]
        rot_deg = float(np.mean(rot_errors))
        ap_mae = float(np.mean(np.abs(preds[:, :, 9] - gt[:, :, 9])))
        return {"pos_rmse_mm": pos_rmse_mm, "rot_deg": rot_deg, "ap_mae": ap_mae}

    rep_results = {}

    # Constant H=8
    pred_const = np.repeat(train_mean, N_eval, axis=0)
    rep_results["Constant Predictor (H=8)"] = eval_preds(pred_const)

    # Damped Kinematic Prior H=8
    pred_kin = np.repeat(train_mean, N_eval, axis=0)
    v_t = proprios[:, 2:5]
    gamma = 0.88
    for h in range(8):
        decay_sum = sum(gamma ** k for k in range(h + 1))
        pred_kin[:, h, :3] = v_t * decay_sum
    rep_results["Damped Kinematic Prior (H=8)"] = eval_preds(pred_kin)

    # Neural Policies
    for model_name, (model, predict_fn) in models_dict.items():
        all_preds = []
        with torch.no_grad():
            for b in val_loader:
                c = b["cloud"].to(device)
                pr = b["proprio"].to(device)
                out = predict_fn(model, c, pr)
                all_preds.append(out.cpu().numpy())
        preds = np.concatenate(all_preds, axis=0)
        rep_results[model_name] = eval_preds(preds)

    return rep_results


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Challenger Verification Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    ckpt_paths = {
        "ACT": "stage2/checkpoints_act/best_checkpoint.pt",
        "CFM": "stage2/checkpoints_cfm/best_checkpoint.pt",
        "MLP": "stage2/checkpoints_mlp/best_checkpoint.pt",
        "DP3": "stage2/checkpoints/phase2_residual/best_checkpoint.pt",
    }

    predict_fns = {
        "ACT": lambda m, c, pr: m.predict_action(c, pr, sample_latent=False),
        "CFM": lambda m, c, pr: m.predict_action(c, pr, num_steps=2),
        "MLP": lambda m, c, pr: m.predict_action(c, pr),
        "DP3": lambda m, c, pr: m.predict_action(c, pr, num_inference_steps=10),
    }

    # Load all models
    models = {}
    for name in ["ACT", "CFM", "MLP", "DP3"]:
        pol, norm, ckpt = load_checkpoint(ckpt_paths[name], name, device)
        models[name] = pol
        num_params = sum(p.numel() for p in pol.parameters() if p.requires_grad)
        print(f"Loaded {name}: {num_params:,} trainable parameters.")

    challenger_summary = {}

    # Stress Test ACT, CFM, MLP
    for name in ["ACT", "CFM", "MLP"]:
        pol = models[name]
        fn = predict_fns[name]
        print("\n" + "=" * 60)
        print(f"          AUDITING MODEL: {name}")
        print("=" * 60)

        # 1. Shapes and batching
        shape_pass = test_shapes_and_batching(pol, fn, name, device)

        # 2. Numerical stability & extreme inputs
        num_pass, num_details = test_numerical_stability(pol, fn, name, device)

        # 3. Input responsiveness & residual activity
        resp_pass, resp_details = test_input_sensitivity_and_residuals(pol, fn, name, device)

        # 4. SO(3) rotation manifold validity
        so3_pass = test_so3_rotation_validity(pol, fn, name, device)

        # 5. Latency & VRAM benchmarking
        perf_data = benchmark_latency_and_vram(pol, fn, name, device)

        challenger_summary[name] = {
            "shape_pass": shape_pass,
            "numerical_pass": num_pass,
            "responsiveness_pass": resp_pass,
            "so3_pass": so3_pass,
            "performance": perf_data,
            "sensitivity_details": resp_details,
            "numerical_details": num_details,
        }

    # Also benchmark DP3 for comparison
    print("\n" + "=" * 60)
    print("          BENCHMARKING BASELINE MODEL: DP3")
    print("=" * 60)
    dp3_perf = benchmark_latency_and_vram(models["DP3"], predict_fns["DP3"], "DP3", device)
    challenger_summary["DP3"] = {"performance": dp3_perf}

    # 6. Replicate Validation Set Metrics
    rep_metrics = replicate_val_metrics(
        {
            "Direct Residual MLP": (models["MLP"], predict_fns["MLP"]),
            "Action Chunking with Transformers (ACT)": (models["ACT"], predict_fns["ACT"]),
            "Conditional Flow Matching (CFM)": (models["CFM"], predict_fns["CFM"]),
            "Residual DP3 Policy": (models["DP3"], predict_fns["DP3"]),
        },
        data_dir="stage1_hand_pose_dataset_20261026",
        device=device,
        val_split=0.15,
    )

    challenger_summary["replicated_val_metrics"] = rep_metrics

    # Save empirical summary to json
    def json_default(o):
        if isinstance(o, (np.bool_, bool)):
            return bool(o)
        if isinstance(o, (np.floating, float)):
            return float(o)
        if isinstance(o, (np.integer, int)):
            return int(o)
        return str(o)

    out_json = Path("stage2/empirical_verification_results.json")
    out_json.write_text(json.dumps(challenger_summary, indent=2, default=json_default))
    print(f"\nEmpirical test results written to: {out_json.resolve()}")


if __name__ == "__main__":
    main()
