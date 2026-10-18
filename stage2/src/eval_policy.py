"""Evaluation and Verification Protocol for 3D Policy (DP3).

Implements the mandatory scientific controls defined in Experiment 12:
1. Constant Predictor Control:
   Ignores observation and outputs the training-set mean action chunk.
   Any valid policy MUST beat this baseline by >= 50% to prove it is learning
   spatial perception rather than memorising trajectory autocorrelation.
2. Trajectory Metrics:
   - Position RMSE in mm
   - Rotation geodesic error in degrees
   - Aperture Mean Absolute Error (MAE)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import RobotDemonstrationDataset, six_d_to_rot
from models.policy import DP3Policy


def rot_err_deg(a_6d: np.ndarray, b_6d: np.ndarray) -> float:
    """Geodesic rotation error in degrees between two 6D continuous representations."""
    Ra = six_d_to_rot(a_6d)
    Rb = six_d_to_rot(b_6d)
    R_rel = Ra.T @ Rb
    trace_val = np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(trace_val)))


def evaluate_predictions(pred_actions: np.ndarray, gt_actions: np.ndarray) -> dict[str, float]:
    """
    Args:
        pred_actions: (N, H, 10)
        gt_actions: (N, H, 10)
    Returns:
        dict of metrics
    """
    # Position: first 3 dims
    pred_p = pred_actions[:, :, :3]
    gt_p = gt_actions[:, :, :3]
    pos_rmse_mm = float(np.mean(np.linalg.norm(pred_p - gt_p, axis=-1)) * 1000.0)

    # Rotation: dims 3 to 9 (6D representation)
    pred_r = pred_actions[:, :, 3:9]
    gt_r = gt_actions[:, :, 3:9]
    rot_errors = []
    for i in range(len(pred_r)):
        for h in range(pred_r.shape[1]):
            rot_errors.append(rot_err_deg(pred_r[i, h], gt_r[i, h]))
    rot_deg = float(np.mean(rot_errors))

    # Aperture: last dim
    pred_ap = pred_actions[:, :, 9]
    gt_ap = gt_actions[:, :, 9]
    ap_mae = float(np.mean(np.abs(pred_ap - gt_ap)))

    return {
        "pos_rmse_mm": pos_rmse_mm,
        "rot_deg": rot_deg,
        "ap_mae": ap_mae,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate DP3 Policy")
    parser.add_argument("--data-dir", type=str, default="stage2/data/synth")
    parser.add_argument("--checkpoint", type=str, default="stage2/checkpoints/best_checkpoint.pt")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--ddim-steps", type=int, default=10, help="DDIM sampling steps")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device(args.device)
    dataset = RobotDemonstrationDataset(data_dir=args.data_dir, augment=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"Error: Checkpoint {ckpt_path} not found.")
        return

    # Load model checkpoint
    print(f"Loading checkpoint from {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt.get("args", {})
    normalizer = None
    if "normalizer_mean" in ckpt and "normalizer_std" in ckpt:
        from models.normalizer import LinearNormalizer
        normalizer = LinearNormalizer(
            ckpt["normalizer_mean"].to(device),
            ckpt["normalizer_std"].to(device),
        ).to(device)

    policy = DP3Policy(
        action_dim=10,
        pred_horizon=cfg.get("pred_horizon", 16),
        cloud_dim=256,
        prop_dim=64,
        time_dim=128,
        normalizer=normalizer,
    ).to(device)
    policy.load_state_dict(ckpt["model_state"])
    policy.eval()

    print("\n" + "=" * 70)
    print("             POLICY EVALUATION & BASELINE CONTROLS")
    print("=" * 70)

    # 1. Compute Constant Predictor Control
    all_gt = []
    all_pred = []
    print("Running DDIM inference across dataset...")
    for batch in loader:
        gt_chunk = batch["action"].numpy()
        all_gt.append(gt_chunk)

        cloud = batch["cloud"].to(device)
        proprio = batch["proprio"].to(device)
        with torch.no_grad():
            pred_chunk = policy.predict_action(cloud, proprio, num_inference_steps=args.ddim_steps)
        all_pred.append(pred_chunk.cpu().numpy())

    gt_actions = np.concatenate(all_gt, axis=0)  # (N, H, 10)
    pred_actions = np.concatenate(all_pred, axis=0)

    # Constant predictor baseline: training-set mean
    mean_action = gt_actions.mean(axis=0, keepdims=True)  # (1, H, 10)
    const_pred = np.repeat(mean_action, len(gt_actions), axis=0)

    res_const = evaluate_predictions(const_pred, gt_actions)
    res_policy = evaluate_predictions(pred_actions, gt_actions)

    pos_gain = (res_const["pos_rmse_mm"] - res_policy["pos_rmse_mm"]) / res_const["pos_rmse_mm"] * 100.0

    print("\n--- RESULTS SUMMARY ---")
    print(f"{'Method / Baseline':<32} {'Pos RMSE (mm)':<16} {'Rot Error (deg)':<18} {'Ap MAE':<10}")
    print("-" * 76)
    print(
        f"{'Constant Predictor (Control)':<32} "
        f"{res_const['pos_rmse_mm']:<16.2f} "
        f"{res_const['rot_deg']:<18.2f} "
        f"{res_const['ap_mae']:<10.3f}"
    )
    print(
        f"{'DP3 Policy (PointNet++ Local)':<32} "
        f"{res_policy['pos_rmse_mm']:<16.2f} "
        f"{res_policy['rot_deg']:<18.2f} "
        f"{res_policy['ap_mae']:<10.3f}"
    )
    print("-" * 76)
    print(f"Policy Improvement vs Constant Baseline: {pos_gain:+.1f}%\n")
    if pos_gain >= 50.0:
        print(">> PASSED GATE: Policy clearly learned spatial geometry and beats constant predictor.")
    else:
        print(">> WARNING: Policy does not yet beat constant baseline by >= 50%. Review data or epochs.")


if __name__ == "__main__":
    main()
