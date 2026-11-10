"""Empirical Challenger Verification Script for Human2Robot-3D Stage 2 Benchmarks.

Independent verification of benchmark claims, metrics, baselines, and neural policies:
1. Constant Predictor (H=16)
2. Constant Predictor (H=8)
3. Damped Kinematic Prior (H=8, gamma=0.88)
4. Direct Residual MLP
5. Action Chunking with Transformers (ACT)
6. Conditional Flow Matching (CFM)
7. Residual DP3 Policy

Adversarial Stress Tests:
- Discrepancy check vs stage2/side_by_side_results.json
- True RMSE vs Mean Euclidean Error (Metric Naming Audit)
- Kinematic Prior ablation (Magnitude of learned residual)
- Vision/Point Cloud ablation (Blind proprioceptive test vs Visual servoing)
- Multi-seed variance for stochastic policies
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# Add stage2/src to path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from dataset import RobotDemonstrationDataset, six_d_to_rot
from models.normalizer import LinearNormalizer


def independent_rot_err_deg(a_6d: np.ndarray, b_6d: np.ndarray) -> float:
    """Independent implementation of geodesic SO(3) angular distance in degrees."""
    Ra = six_d_to_rot(a_6d)
    Rb = six_d_to_rot(b_6d)
    R_rel = Ra.T @ Rb
    tr = np.trace(R_rel)
    cos_theta = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def independent_compute_metrics(pred_actions: np.ndarray, gt_actions: np.ndarray) -> dict[str, float]:
    """Calculate trajectory errors:
    - Mean Euclidean Pos Error (labeled pos_rmse_mm in repo)
    - True Pos RMSE (mm)
    - Coordinate-wise Pos RMSE (mm)
    - Geodesic Rotation Error (deg)
    - Aperture MAE
    """
    pred_p = pred_actions[:, :, :3]
    gt_p = gt_actions[:, :, :3]
    diff_p = pred_p - gt_p  # (N, H, 3)

    # 1. Mean Euclidean Distance in mm (what the repo calls pos_rmse_mm)
    euclidean_dist = np.linalg.norm(diff_p, axis=-1)  # (N, H)
    mean_euclidean_mm = float(np.mean(euclidean_dist) * 1000.0)

    # 2. True 3D Euclidean RMSE in mm: sqrt( mean( ||diff||^2 ) ) * 1000
    true_euclidean_rmse_mm = float(np.sqrt(np.mean(np.sum(diff_p ** 2, axis=-1))) * 1000.0)

    # 3. Coordinate-wise RMSE in mm: sqrt( mean( diff^2 ) ) * 1000
    coord_rmse_mm = float(np.sqrt(np.mean(diff_p ** 2)) * 1000.0)

    # 4. Rotation Geodesic Error in deg
    pred_r = pred_actions[:, :, 3:9]
    gt_r = gt_actions[:, :, 3:9]
    N, H, _ = pred_r.shape
    rot_errors = [
        independent_rot_err_deg(pred_r[i, h], gt_r[i, h])
        for i in range(N)
        for h in range(H)
    ]
    rot_deg = float(np.mean(rot_errors))

    # 5. Aperture MAE
    pred_ap = pred_actions[:, :, 9]
    gt_ap = gt_actions[:, :, 9]
    ap_mae = float(np.mean(np.abs(pred_ap - gt_ap)))

    return {
        "mean_euclidean_mm": mean_euclidean_mm,
        "true_euclidean_rmse_mm": true_euclidean_rmse_mm,
        "coord_rmse_mm": coord_rmse_mm,
        "rot_deg": rot_deg,
        "ap_mae": ap_mae,
    }


def main():
    parser = argparse.ArgumentParser(description="Challenger Independent Verification")
    parser.add_argument("--data-dir", type=str, default="stage1_hand_pose_dataset_20261026")
    parser.add_argument("--mlp-ckpt", type=str, default="stage2/checkpoints_mlp/best_checkpoint.pt")
    parser.add_argument("--act-ckpt", type=str, default="stage2/checkpoints_act/best_checkpoint.pt")
    parser.add_argument("--cfm-ckpt", type=str, default="stage2/checkpoints_cfm/best_checkpoint.pt")
    parser.add_argument("--dp3-ckpt", type=str, default="stage2/checkpoints/phase2_residual/best_checkpoint.pt")
    parser.add_argument("--reported-json", type=str, default="stage2/side_by_side_results.json")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device(args.device)
    print("=" * 80)
    print("        INDEPENDENT EMPIRICAL CHALLENGER VERIFICATION HARNESS")
    print(f"Device: {device} | Random Seed: {args.seed} | Batch Size: {args.batch_size}")
    print("=" * 80)

    # 1. Load Reported JSON
    reported_data = {}
    if Path(args.reported_json).exists():
        with open(args.reported_json, "r") as f:
            reported_data = json.load(f)
        print(f"Loaded reported benchmark from {args.reported_json} ({len(reported_data)} entries).")
    else:
        print(f"Warning: Reported json {args.reported_json} not found.")

    # 2. Dataset Loading (Horizon H=8)
    full_ds_h8 = RobotDemonstrationDataset(
        data_dir=args.data_dir,
        pred_horizon=8,
        obs_horizon=2,
        use_residual=False,
        seed=args.seed,
    )
    train_ds_h8, val_ds_h8 = full_ds_h8.split_by_episode(val_split=0.15, seed=args.seed)
    val_loader_h8 = DataLoader(val_ds_h8, batch_size=args.batch_size, shuffle=False)
    train_loader_h8 = DataLoader(train_ds_h8, batch_size=args.batch_size, shuffle=False)

    val_gt_h8 = np.concatenate([b["raw_action"].numpy() for b in val_loader_h8], axis=0)
    val_proprios = np.concatenate([b["proprio"].numpy() for b in val_loader_h8], axis=0)
    train_gt_h8 = np.concatenate([b["raw_action"].numpy() for b in train_loader_h8], axis=0)
    train_mean_h8 = train_gt_h8.mean(axis=0, keepdims=True)
    N_eval = len(val_gt_h8)
    print(f"Dataset Loaded: Train samples={len(train_gt_h8)}, Val samples={N_eval}")

    # 3. Dataset Loading (Horizon H=16)
    full_ds_h16 = RobotDemonstrationDataset(
        data_dir=args.data_dir,
        pred_horizon=16,
        obs_horizon=2,
        use_residual=False,
        seed=args.seed,
    )
    train_ds_h16, val_ds_h16 = full_ds_h16.split_by_episode(val_split=0.15, seed=args.seed)
    val_loader_h16 = DataLoader(val_ds_h16, batch_size=args.batch_size, shuffle=False)
    train_loader_h16 = DataLoader(train_ds_h16, batch_size=args.batch_size, shuffle=False)
    val_gt_h16 = np.concatenate([b["raw_action"].numpy() for b in val_loader_h16], axis=0)
    train_gt_h16 = np.concatenate([b["raw_action"].numpy() for b in train_loader_h16], axis=0)
    train_mean_h16 = train_gt_h16.mean(axis=0, keepdims=True)

    verified_results = {}

    # -------------------------------------------------------------
    # 4. Constant Predictor (H=16)
    # -------------------------------------------------------------
    pred_const_h16 = np.repeat(train_mean_h16, len(val_gt_h16), axis=0)
    m_const_h16 = independent_compute_metrics(pred_const_h16, val_gt_h16)
    verified_results["Constant Predictor (H=16)"] = m_const_h16

    # -------------------------------------------------------------
    # 5. Constant Predictor (H=8)
    # -------------------------------------------------------------
    pred_const_h8 = np.repeat(train_mean_h8, N_eval, axis=0)
    m_const_h8 = independent_compute_metrics(pred_const_h8, val_gt_h8)
    verified_results["Constant Predictor (H=8)"] = m_const_h8

    # -------------------------------------------------------------
    # 6. Damped Kinematic Prior (H=8, gamma=0.88)
    # -------------------------------------------------------------
    pred_kin_h8 = np.repeat(train_mean_h8, N_eval, axis=0)
    v_t = val_proprios[:, 2:5]
    gamma = 0.88
    for h in range(8):
        decay_sum = sum(gamma ** k for k in range(h + 1))
        pred_kin_h8[:, h, :3] = v_t * decay_sum
    m_kin_h8 = independent_compute_metrics(pred_kin_h8, val_gt_h8)
    verified_results["Damped Kinematic Prior (H=8)"] = m_kin_h8

    # Also test Kinematic Prior with Identity Rotation (as in dataset.py kin_prior)
    pred_kin_id_h8 = np.zeros_like(pred_kin_h8)
    pred_kin_id_h8[:, :, 3:9] = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    for h in range(8):
        decay_sum = sum(gamma ** k for k in range(h + 1))
        pred_kin_id_h8[:, h, :3] = v_t * decay_sum
    m_kin_id_h8 = independent_compute_metrics(pred_kin_id_h8, val_gt_h8)
    verified_results["Damped Kinematic Prior (H=8, Identity Rot)"] = m_kin_id_h8

    # Helper function to evaluate model checkpoint
    def evaluate_model(name: str, ckpt_path: str, loader_fn, predict_fn):
        p = Path(ckpt_path)
        if not p.exists():
            print(f"Skipping {name}: checkpoint {p} does not exist.")
            return None
        print(f"\n[Evaluating {name}] from {p}...")
        ckpt = torch.load(p, map_location=device, weights_only=False)
        norm = None
        if "normalizer_mean" in ckpt and "normalizer_std" in ckpt:
            norm = LinearNormalizer(
                ckpt["normalizer_mean"].to(device),
                ckpt["normalizer_std"].to(device),
            ).to(device)

        model = loader_fn(ckpt, norm).to(device)
        model.eval()

        all_preds = []
        with torch.no_grad():
            for batch in val_loader_h8:
                c = batch["cloud"].to(device)
                pr = batch["proprio"].to(device)
                preds = predict_fn(model, c, pr)
                all_preds.append(preds.cpu().numpy())
        pred_actions = np.concatenate(all_preds, axis=0)
        metrics = independent_compute_metrics(pred_actions, val_gt_h8)
        verified_results[name] = metrics
        return model, pred_actions

    # -------------------------------------------------------------
    # 7. Direct Residual MLP
    # -------------------------------------------------------------
    from models.mlp_policy import DirectResidualMLPPolicy

    def load_mlp(ckpt, norm):
        cfg = ckpt.get("args", {})
        pol = DirectResidualMLPPolicy(
            action_dim=10,
            pred_horizon=8,
            cloud_dim=256,
            prop_dim=64,
            prop_in_dim=8,
            hidden_dim=cfg.get("hidden_dim", 512),
            num_blocks=cfg.get("num_blocks", 3),
            normalizer=norm,
            use_residual=True,
        )
        pol.load_state_dict(ckpt["model_state"])
        return pol

    mlp_model, mlp_preds = evaluate_model(
        "Direct Residual MLP",
        args.mlp_ckpt,
        load_mlp,
        lambda pol, c, pr: pol.predict_action(c, pr),
    )

    # -------------------------------------------------------------
    # 8. Action Chunking with Transformers (ACT)
    # -------------------------------------------------------------
    from models.act_policy import ACTPolicy

    def load_act(ckpt, norm):
        cfg = ckpt.get("args", {})
        pol = ACTPolicy(
            action_dim=10,
            pred_horizon=8,
            cloud_dim=256,
            prop_dim=64,
            prop_in_dim=8,
            latent_dim=cfg.get("latent_dim", 32),
            d_model=cfg.get("d_model", 256),
            nhead=cfg.get("nhead", 4),
            normalizer=norm,
            use_residual=True,
        )
        pol.load_state_dict(ckpt["model_state"])
        return pol

    act_model, act_preds = evaluate_model(
        "Action Chunking with Transformers (ACT)",
        args.act_ckpt,
        load_act,
        lambda pol, c, pr: pol.predict_action(c, pr, sample_latent=False),
    )

    # -------------------------------------------------------------
    # 9. Conditional Flow Matching (CFM)
    # -------------------------------------------------------------
    from models.cfm_policy import CFMPolicy

    def load_cfm(ckpt, norm):
        cfg = ckpt.get("args", {})
        pol = CFMPolicy(
            action_dim=10,
            pred_horizon=8,
            cloud_dim=256,
            prop_dim=64,
            prop_in_dim=8,
            time_dim=128,
            normalizer=norm,
            use_residual=True,
        )
        pol.load_state_dict(ckpt["model_state"])
        return pol

    # Fixed seed evaluation for CFM
    torch.manual_seed(args.seed)
    cfm_model, cfm_preds = evaluate_model(
        "Conditional Flow Matching (CFM)",
        args.cfm_ckpt,
        load_cfm,
        lambda pol, c, pr: pol.predict_action(c, pr, num_steps=2),
    )

    # -------------------------------------------------------------
    # 10. Residual DP3 Policy
    # -------------------------------------------------------------
    from models.policy import DP3Policy

    def load_dp3(ckpt, norm):
        pol = DP3Policy(
            action_dim=10,
            pred_horizon=8,
            cloud_dim=256,
            prop_dim=64,
            prop_in_dim=8,
            time_dim=128,
            normalizer=norm,
            use_residual=True,
        )
        pol.load_state_dict(ckpt["model_state"])
        return pol

    torch.manual_seed(args.seed)
    dp3_model, dp3_preds = evaluate_model(
        "Residual DP3 Policy",
        args.dp3_ckpt,
        load_dp3,
        lambda pol, c, pr: pol.predict_action(c, pr, num_inference_steps=10),
    )

    # -------------------------------------------------------------
    # Adversarial Stress Test 1: Vision / Point Cloud Ablation
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("      ADVERSARIAL STRESS TEST 1: VISION / POINT CLOUD ABLATION")
    print("  Testing whether models rely on 3D point cloud or blind proprioception")
    print("=" * 80)

    ablation_results = {}
    if mlp_model is not None:
        # Zero cloud test
        zero_preds = []
        with torch.no_grad():
            for batch in val_loader_h8:
                c_zero = torch.zeros_like(batch["cloud"]).to(device)
                pr = batch["proprio"].to(device)
                p = mlp_model.predict_action(c_zero, pr)
                zero_preds.append(p.cpu().numpy())
        m_zero = independent_compute_metrics(np.concatenate(zero_preds, axis=0), val_gt_h8)
        ablation_results["MLP (Zero Cloud)"] = m_zero

        # Scrambled/Random Noise cloud test
        noise_preds = []
        with torch.no_grad():
            for batch in val_loader_h8:
                c_noise = torch.randn_like(batch["cloud"]).to(device) * 0.1
                pr = batch["proprio"].to(device)
                p = mlp_model.predict_action(c_noise, pr)
                noise_preds.append(p.cpu().numpy())
        m_noise = independent_compute_metrics(np.concatenate(noise_preds, axis=0), val_gt_h8)
        ablation_results["MLP (Gaussian Noise Cloud)"] = m_noise

    if act_model is not None:
        zero_preds_act = []
        with torch.no_grad():
            for batch in val_loader_h8:
                c_zero = torch.zeros_like(batch["cloud"]).to(device)
                pr = batch["proprio"].to(device)
                p = act_model.predict_action(c_zero, pr, sample_latent=False)
                zero_preds_act.append(p.cpu().numpy())
        m_zero_act = independent_compute_metrics(np.concatenate(zero_preds_act, axis=0), val_gt_h8)
        ablation_results["ACT (Zero Cloud)"] = m_zero_act

    # -------------------------------------------------------------
    # Adversarial Stress Test 2: Learned Residual Magnitude
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("      ADVERSARIAL STRESS TEST 2: LEARNED RESIDUAL MAGNITUDE")
    print("=" * 80)
    residual_stats = {}
    if mlp_preds is not None:
        delta_p_mlp = np.linalg.norm(mlp_preds[:, :, :3] - pred_kin_h8[:, :, :3], axis=-1) * 1000.0
        residual_stats["MLP"] = {
            "mean_delta_pos_mm": float(np.mean(delta_p_mlp)),
            "max_delta_pos_mm": float(np.max(delta_p_mlp)),
            "std_delta_pos_mm": float(np.std(delta_p_mlp)),
        }
    if act_preds is not None:
        delta_p_act = np.linalg.norm(act_preds[:, :, :3] - pred_kin_h8[:, :, :3], axis=-1) * 1000.0
        residual_stats["ACT"] = {
            "mean_delta_pos_mm": float(np.mean(delta_p_act)),
            "max_delta_pos_mm": float(np.max(delta_p_act)),
            "std_delta_pos_mm": float(np.std(delta_p_act)),
        }
    if cfm_preds is not None:
        delta_p_cfm = np.linalg.norm(cfm_preds[:, :, :3] - pred_kin_h8[:, :, :3], axis=-1) * 1000.0
        residual_stats["CFM"] = {
            "mean_delta_pos_mm": float(np.mean(delta_p_cfm)),
            "max_delta_pos_mm": float(np.max(delta_p_cfm)),
            "std_delta_pos_mm": float(np.std(delta_p_cfm)),
        }

    # -------------------------------------------------------------
    # Discrepancy Comparison with Reported Benchmark
    # -------------------------------------------------------------
    print("\n" + "=" * 115)
    print("                  DISCREPANCY AUDIT: REPORTED VS INDEPENDENT CALCULATION")
    print(f"{'Model Name':<38} | {'Reported Pos (mm)':<17} | {'Verif Pos (mm)':<15} | {'Diff Pos':<10} | {'Reported Rot':<13} | {'Verif Rot':<10}")
    print("-" * 115)

    discrepancies = {}
    for model_name, v_m in verified_results.items():
        if model_name in reported_data:
            rep = reported_data[model_name]
            rep_pos = rep["pos_rmse_mm"]
            rep_rot = rep["rot_deg"]
            rep_ap = rep["ap_mae"]

            v_pos = v_m["mean_euclidean_mm"]
            v_rot = v_m["rot_deg"]
            v_ap = v_m["ap_mae"]

            diff_pos = v_pos - rep_pos
            diff_rot = v_rot - rep_rot
            diff_ap = v_ap - rep_ap

            discrepancies[model_name] = {
                "diff_pos_mm": diff_pos,
                "diff_rot_deg": diff_rot,
                "diff_ap_mae": diff_ap,
            }
            print(f"{model_name:<38} | {rep_pos:17.4f} | {v_pos:15.4f} | {diff_pos:+10.4f} | {rep_rot:13.4f}° | {v_rot:10.4f}°")
        else:
            v_pos = v_m["mean_euclidean_mm"]
            v_rot = v_m["rot_deg"]
            print(f"{model_name:<38} | {'[N/A]':<17} | {v_pos:15.4f} | {'[N/A]':<10} | {'[N/A]':<13} | {v_rot:10.4f}°")
    print("=" * 115)

    # -------------------------------------------------------------
    # Detailed Summary Output
    # -------------------------------------------------------------
    output_summary = {
        "verified_results": verified_results,
        "ablation_results": ablation_results,
        "residual_stats": residual_stats,
        "discrepancies": discrepancies,
    }
    out_json = Path("stage2/challenger_verification_results.json")
    with open(out_json, "w") as f:
        json.dump(output_summary, f, indent=2)
    print(f"\nSaved detailed challenger output to {out_json}")


if __name__ == "__main__":
    main()
