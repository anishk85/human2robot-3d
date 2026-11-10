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
    parser.add_argument("--pred-horizon", type=int, default=None, help="Override prediction horizon")
    parser.add_argument("--obs-horizon", type=int, default=None, help="Override observation horizon")
    parser.add_argument("--use-residual", action="store_true", default=None, help="Evaluate residual policy")
    parser.add_argument("--no-residual", dest="use_residual", action="store_false", help="Disable residual policy")
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt_path = Path(args.checkpoint)
    policy = None
    pred_horizon = args.pred_horizon or 8
    obs_horizon = args.obs_horizon or 2
    use_residual = False

    if ckpt_path.exists():
        print(f"Loading checkpoint from {ckpt_path}...")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt.get("args", {})
        if args.pred_horizon is None:
            pred_horizon = cfg.get("pred_horizon", 8)
        if args.obs_horizon is None:
            obs_horizon = cfg.get("obs_horizon", 2)
        if args.use_residual is None:
            use_residual = cfg.get("use_residual", False)
        else:
            use_residual = args.use_residual

        normalizer = None
        if "normalizer_mean" in ckpt and "normalizer_std" in ckpt:
            from models.normalizer import LinearNormalizer
            normalizer = LinearNormalizer(
                ckpt["normalizer_mean"].to(device),
                ckpt["normalizer_std"].to(device),
            ).to(device)

        prop_in_dim = 8 if obs_horizon >= 2 else 2
        policy = DP3Policy(
            action_dim=10,
            pred_horizon=pred_horizon,
            cloud_dim=256,
            prop_dim=64,
            prop_in_dim=prop_in_dim,
            time_dim=128,
            normalizer=normalizer,
            use_residual=use_residual,
        ).to(device)
        policy.load_state_dict(ckpt["model_state"])
        policy.eval()
    else:
        print(f"Notice: Checkpoint {ckpt_path} not found. Running baseline evaluations only.")

    dataset = RobotDemonstrationDataset(
        data_dir=args.data_dir,
        pred_horizon=pred_horizon,
        obs_horizon=obs_horizon,
        use_residual=use_residual,
        augment=False,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    print("\n" + "=" * 70)
    print("             POLICY EVALUATION & BASELINE CONTROLS")
    print(f"Horizon: H={pred_horizon} | Obs Horizon: To={obs_horizon} | Use Residual: {use_residual} | Samples: {len(dataset)}")
    print("=" * 70)

    # 1. Collect predictions, ground-truth actions, and velocities
    all_gt = []
    all_pred = []
    all_proprio = []
    print("Running evaluation across dataset...")
    for batch in loader:
        gt_chunk = (batch["raw_action"] if "raw_action" in batch else batch["action"]).numpy()
        all_gt.append(gt_chunk)
        proprio = batch["proprio"]
        all_proprio.append(proprio.numpy())

        if policy is not None:
            cloud = batch["cloud"].to(device)
            prop = proprio.to(device)
            with torch.no_grad():
                pred_chunk = policy.predict_action(cloud, prop, num_inference_steps=args.ddim_steps)
            all_pred.append(pred_chunk.cpu().numpy())

    gt_actions = np.concatenate(all_gt, axis=0)  # (N, H, 10)
    proprios = np.concatenate(all_proprio, axis=0)  # (N, prop_dim)

    # 2. Constant Predictor Control: training-set mean
    mean_action = gt_actions.mean(axis=0, keepdims=True)  # (1, H, 10)
    const_pred = np.repeat(mean_action, len(gt_actions), axis=0)

    # 3. Damped Kinematic Prior Baseline (v_t extrapolated with gamma=0.88)
    kin_pred = np.repeat(mean_action, len(gt_actions), axis=0)
    if obs_horizon >= 2 and proprios.shape[1] >= 5:
        v_t = proprios[:, 2:5]  # (N, 3) linear velocity in TCP frame
        gamma = 0.88
        for h in range(pred_horizon):
            # Cumulative displacement: sum_{k=1}^{h+1} v_t * gamma^{k-1}
            decay_sum = sum(gamma ** k for k in range(h + 1))
            kin_pred[:, h, :3] = v_t * decay_sum

    res_const = evaluate_predictions(const_pred, gt_actions)
    res_kin = evaluate_predictions(kin_pred, gt_actions)

    print("\n--- RESULTS SUMMARY ---")
    print(f"{'Method / Baseline':<32} {'Pos RMSE (mm)':<16} {'Rot Error (deg)':<18} {'Ap MAE':<10}")
    print("-" * 76)
    print(
        f"{'Constant Predictor (Control)':<32} "
        f"{res_const['pos_rmse_mm']:<16.2f} "
        f"{res_const['rot_deg']:<18.2f} "
        f"{res_const['ap_mae']:<10.3f}"
    )
    kin_gain = (res_const["pos_rmse_mm"] - res_kin["pos_rmse_mm"]) / res_const["pos_rmse_mm"] * 100.0
    print(
        f"{'Damped Kinematic Prior':<32} "
        f"{res_kin['pos_rmse_mm']:<16.2f} "
        f"{res_kin['rot_deg']:<18.2f} "
        f"{res_kin['ap_mae']:<10.3f}"
    )
    print(f"Kinematic Prior Gain vs Constant Baseline: {kin_gain:+.1f}%")

    if policy is not None and all_pred:
        pred_actions = np.concatenate(all_pred, axis=0)
        res_policy = evaluate_predictions(pred_actions, gt_actions)
        pos_gain = (res_const["pos_rmse_mm"] - res_policy["pos_rmse_mm"]) / res_const["pos_rmse_mm"] * 100.0
        print("-" * 76)
        print(
            f"{'DP3 Policy (PointNet++ Local)':<32} "
            f"{res_policy['pos_rmse_mm']:<16.2f} "
            f"{res_policy['rot_deg']:<18.2f} "
            f"{res_policy['ap_mae']:<10.3f}"
        )
        print(f"Policy Improvement vs Constant Baseline: {pos_gain:+.1f}%\n")
        if pos_gain >= 50.0:
            print(">> PASSED GATE: Policy clearly learned spatial geometry and beats constant predictor by >= 50%.")
        else:
            print(">> STATUS: Policy evaluated. Follow Phase 2 residual policy to reach >= 50% target.")


if __name__ == "__main__":
    main()
