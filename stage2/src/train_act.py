"""Training Script for Action Chunking with Transformers (ACT).

Trains Transformer CVAE policy on human-to-robot hand pose demonstrations.
Optimized for NVIDIA RTX 2050 Mobile (4 GB VRAM) with AMP FP16.
Features:
- Strict episode-level train/val partitioning.
- 5-epoch linear KL warmup schedule to prevent posterior collapse.
- Cosine Annealing learning rate schedule.
- Checkpoint saving compatible with benchmark suite.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import RobotDemonstrationDataset
from models.act_policy import ACTPolicy
from models.normalizer import LinearNormalizer


def parse_args():
    parser = argparse.ArgumentParser(description="Train ACT Policy")
    parser.add_argument("--data-dir", type=str, default="stage1_hand_pose_dataset_20261026")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--pred-horizon", type=int, default=8)
    parser.add_argument("--obs-horizon", type=int, default=2)
    parser.add_argument("--num-points", type=int, default=1024)
    parser.add_argument("--checkpoint-dir", type=str, default="stage2/checkpoints_act")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use-amp", action="store_true", default=True)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--w-pos", type=float, default=2.0)
    parser.add_argument("--w-rot", type=float, default=0.5)
    parser.add_argument("--w-ap", type=float, default=3.0)
    parser.add_argument("--kl-weight", type=float, default=1.0)
    parser.add_argument("--kl-warmup-epochs", type=int, default=5)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--use-residual", action="store_true", default=True)
    parser.add_argument("--no-residual", dest="use_residual", action="store_false")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("      ACTION CHUNKING WITH TRANSFORMERS (ACT): POLICY TRAINING")
    print("=" * 75)
    print(f"Device:          {device} (AMP={args.use_amp and device.type == 'cuda'})")
    if device.type == "cuda":
        print(f"GPU Name:        {torch.cuda.get_device_name(0)}")
        print(f"Total VRAM:      {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    print(f"Data Directory:  {args.data_dir}")
    print(f"Batch Size:      {args.batch_size} | Epochs: {args.epochs} | Horizon: {args.pred_horizon}")
    print(f"KL Target Weight:{args.kl_weight} (Warmup over {args.kl_warmup_epochs} epochs)")
    print("-" * 75)

    # 1. Dataset & Episode-Level Split
    full_dataset = RobotDemonstrationDataset(
        data_dir=args.data_dir,
        pred_horizon=args.pred_horizon,
        obs_horizon=args.obs_horizon,
        use_residual=args.use_residual,
        num_points=args.num_points,
        augment=True,
    )
    train_ds, val_ds = full_dataset.split_by_episode(val_split=args.val_split, seed=42)
    train_size = len(train_ds)
    val_size = len(val_ds)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
        persistent_workers=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        persistent_workers=True,
    )
    print(f"Train samples:   {train_size} | Val samples: {val_size}")
    print(f"Use Residual:    {args.use_residual}")

    print("Computing dataset per-step action normalization statistics...")
    act_mean, act_std = full_dataset.get_action_stats(per_step=True)
    normalizer = LinearNormalizer(act_mean, act_std).to(device)

    # 2. Policy Initialization
    prop_in_dim = 8 if args.obs_horizon >= 2 else 2
    loss_weights = (args.w_pos, args.w_rot, args.w_ap)
    policy = ACTPolicy(
        action_dim=10,
        pred_horizon=args.pred_horizon,
        cloud_dim=256,
        prop_dim=64,
        prop_in_dim=prop_in_dim,
        latent_dim=32,
        d_model=256,
        nhead=4,
        num_encoder_layers=4,
        num_decoder_layers=4,
        dim_feedforward=512,
        dropout=0.1,
        kl_weight=args.kl_weight,
        normalizer=normalizer,
        loss_weights=loss_weights,
        use_residual=args.use_residual,
    ).to(device)

    total_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params / 1e6:.2f}M | Latent z: R^32 | Loss Weights: {loss_weights}")

    # 3. Optimizer, LR Scheduler & Scaler
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def get_lr_lambda(epoch_idx):
        if epoch_idx < args.warmup_epochs:
            return float(epoch_idx + 1) / float(max(1, args.warmup_epochs))
        progress = float(epoch_idx - args.warmup_epochs) / float(max(1, args.epochs - args.warmup_epochs))
        return max(0.01, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=get_lr_lambda)
    scaler = torch.amp.GradScaler('cuda', enabled=(args.use_amp and device.type == "cuda"))

    best_val_loss = float("inf")

    # 4. Training Loop
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        policy.train()
        train_loss = 0.0
        train_recon = 0.0
        train_kl = 0.0

        # Calculate current KL weight via warmup schedule
        curr_kl_weight = args.kl_weight * min(1.0, float(epoch) / float(max(1, args.kl_warmup_epochs)))

        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()

            with torch.amp.autocast('cuda', enabled=(args.use_amp and device.type == "cuda")):
                loss, loss_dict = policy.compute_loss(batch, kl_weight_override=curr_kl_weight, return_dict=True)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * len(batch["action"])
            train_recon += loss_dict["recon_loss"] * len(batch["action"])
            train_kl += loss_dict["kl_loss"] * len(batch["action"])

        train_loss /= train_size
        train_recon /= train_size
        train_kl /= train_size
        scheduler.step()

        # Validation Loop
        policy.eval()
        val_loss = 0.0
        val_recon = 0.0
        val_kl = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast('cuda', enabled=(args.use_amp and device.type == "cuda")):
                    loss, loss_dict = policy.compute_loss(batch, kl_weight_override=curr_kl_weight, return_dict=True)
                val_loss += loss.item() * len(batch["action"])
                val_recon += loss_dict["recon_loss"] * len(batch["action"])
                val_kl += loss_dict["kl_loss"] * len(batch["action"])
        val_loss /= val_size
        val_recon /= val_size
        val_kl /= val_size

        dt = time.time() - t0
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} | "
            f"Train: {train_loss:.4f} (Recon: {train_recon:.4f}, KL: {train_kl:.3f}) | "
            f"Val: {val_loss:.4f} (Recon: {val_recon:.4f}, KL: {val_kl:.3f}) | "
            f"Beta: {curr_kl_weight:.3f} | LR: {scheduler.get_last_lr()[0]:.2e} | "
            f"Time: {dt:.1f}s",
            flush=True,
        )

        # Save Best Checkpoint (based on val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": policy.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "val_loss": val_loss,
                    "val_recon": val_recon,
                    "val_kl": val_kl,
                    "normalizer_mean": act_mean.cpu(),
                    "normalizer_std": act_std.cpu(),
                    "args": vars(args),
                },
                ckpt_dir / "best_checkpoint.pt",
            )

        if epoch % 10 == 0 or epoch == args.epochs:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": policy.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "val_loss": val_loss,
                    "normalizer_mean": act_mean.cpu(),
                    "normalizer_std": act_std.cpu(),
                    "args": vars(args),
                },
                ckpt_dir / "latest_checkpoint.pt",
            )

    print("-" * 75)
    print(f"ACT Training Complete! Best Val Loss: {best_val_loss:.4f}")
    print(f"Checkpoints saved to: {ckpt_dir.resolve()}")


if __name__ == "__main__":
    main()
