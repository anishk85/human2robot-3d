"""Training Script for Object-Conditioned 3D Robot Policies (Phase 4).

Integrates synthesized relative object context tokens [p_obj - p_t, R_t^T R_obj] (9D)
into the policy proprioception trunk (total 17D: 8D kinematics + 9D object context),
enabling closed-loop visual servoing to target grasp poses.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import RobotDemonstrationDataset
from models.normalizer import LinearNormalizer
from eval_policy import evaluate_predictions


def parse_args():
    parser = argparse.ArgumentParser(description="Train Object-Conditioned 3D Policy")
    parser.add_argument("--data-dir", type=str, default="stage1_hand_pose_dataset_20261026")
    parser.add_argument("--checkpoint-dir", type=str, default="stage2/checkpoints_object_policy")
    parser.add_argument("--model-type", type=str, default="mlp", choices=["mlp", "act"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use-amp", action="store_true", default=True)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("      PHASE 4: OBJECT-CONDITIONED VISUAL SERVOING POLICY TRAINING")
    print("=" * 80)
    print(f"Device:          {device} (AMP={args.use_amp and device.type == 'cuda'})")
    print(f"Model Type:      {args.model_type.upper()} | Proprio Dim: 17 (8D Kinematics + 9D Object Token)")
    print(f"Data Directory:  {args.data_dir} | Epochs: {args.epochs}")
    print("-" * 80)

    # 1. Dataset with Object Context
    full_ds = RobotDemonstrationDataset(
        data_dir=args.data_dir,
        pred_horizon=8,
        obs_horizon=2,
        use_residual=True,
        use_object_context=True,
        augment=True,
    )
    train_ds, val_ds = full_ds.split_by_episode(val_split=args.val_split, seed=42)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)

    print(f"Train samples:   {len(train_ds)} | Val samples: {len(val_ds)} (Episode Split)")

    # 2. Action Normalizer
    act_mean, act_std = full_ds.get_action_stats(per_step=True)
    normalizer = LinearNormalizer(act_mean, act_std).to(device)

    # 3. Model
    if args.model_type == "act":
        from models.act_policy import ACTPolicy
        policy = ACTPolicy(
            action_dim=10,
            pred_horizon=8,
            cloud_dim=256,
            prop_dim=64,
            prop_in_dim=17,
            latent_dim=32,
            d_model=256,
            nhead=4,
            normalizer=normalizer,
            use_residual=True,
        ).to(device)
    else:
        from models.mlp_policy import DirectResidualMLPPolicy
        policy = DirectResidualMLPPolicy(
            action_dim=10,
            pred_horizon=8,
            cloud_dim=256,
            prop_dim=64,
            prop_in_dim=17,
            hidden_dim=512,
            num_blocks=3,
            normalizer=normalizer,
            use_residual=True,
        ).to(device)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda', enabled=(args.use_amp and device.type == "cuda"))

    best_val_pos_rmse = float("inf")

    # 4. Training Loop
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        policy.train()
        train_loss = 0.0

        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=(args.use_amp and device.type == "cuda")):
                loss = policy.compute_loss(batch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * len(batch["action"])

        train_loss /= len(train_ds)
        scheduler.step()

        # Validation Evaluation
        policy.eval()
        all_gt, all_pred = [], []
        with torch.no_grad():
            for batch in val_loader:
                all_gt.append(batch["raw_action"].numpy())
                c = batch["cloud"].to(device)
                pr = batch["proprio"].to(device)
                if args.model_type == "act":
                    pred = policy.predict_action(c, pr, sample_latent=False)
                else:
                    pred = policy.predict_action(c, pr)
                all_pred.append(pred.cpu().numpy())

        gt = np.concatenate(all_gt, axis=0)
        preds = np.concatenate(all_pred, axis=0)
        metrics = evaluate_predictions(preds, gt)
        pos_rmse = metrics["pos_rmse_mm"]

        dt = time.time() - t0
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Loss: {train_loss:.4f} | "
            f"Val Pos RMSE: {pos_rmse:.2f} mm | "
            f"Rot: {metrics['rot_deg']:.2f}° | "
            f"Ap: {metrics['ap_mae']:.3f} | "
            f"Time: {dt:.1f}s",
            flush=True,
        )

        if pos_rmse < best_val_pos_rmse:
            best_val_pos_rmse = pos_rmse
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": policy.state_dict(),
                    "val_metrics": metrics,
                    "normalizer_mean": act_mean.cpu(),
                    "normalizer_std": act_std.cpu(),
                    "args": {**vars(args), "pred_horizon": 8, "obs_horizon": 2, "prop_in_dim": 17, "use_residual": True},
                },
                ckpt_dir / "best_checkpoint.pt",
            )

    print("-" * 80)
    print(f"Training Complete! Best Object-Conditioned Val Pos RMSE: {best_val_pos_rmse:.2f} mm")
    print(f"Checkpoint saved to: {(ckpt_dir / 'best_checkpoint.pt').resolve()}")
    print("=" * 80)


if __name__ == "__main__":
    main()
