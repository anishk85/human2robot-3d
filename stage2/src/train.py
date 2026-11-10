"""Training Script for 3D Diffusion Policy (DP3).

Supports:
- Local training on RTX 2050 (4 GB VRAM) with Automatic Mixed Precision (AMP FP16).
- Scaled remote GPU cluster training with larger batch sizes (B=64/128).
- Progress logging, checkpointing, and validation error evaluation.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from dataset import RobotDemonstrationDataset, six_d_to_rot
from models.policy import DP3Policy


def rot_err_deg(a_6d: np.ndarray, b_6d: np.ndarray) -> float:
    """Compute angular rotation error between two 6D continuous representations."""
    Ra = six_d_to_rot(a_6d)
    Rb = six_d_to_rot(b_6d)
    R_rel = Ra.T @ Rb
    trace_val = np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(trace_val)))


def parse_args():
    parser = argparse.ArgumentParser(description="Train DP3 Robot Policy")
    parser.add_argument("--data-dir", type=str, default="stage2/data/synth", help="Path to .npz episodes")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (32 for RTX 2050 4GB, 64 for remote)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--pred-horizon", type=int, default=8, help="Action prediction horizon")
    parser.add_argument("--obs-horizon", type=int, default=2, help="Observation horizon (2 for velocity conditioning)")
    parser.add_argument("--num-points", type=int, default=1024, help="Points per cloud")
    parser.add_argument("--checkpoint-dir", type=str, default="stage2/checkpoints", help="Model output dir")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use-amp", action="store_true", default=True, help="Use FP16 Automatic Mixed Precision")
    parser.add_argument("--val-split", type=float, default=0.15, help="Validation fraction")
    parser.add_argument("--w-pos", type=float, default=2.0, help="Loss weight for 3D translation")
    parser.add_argument("--w-rot", type=float, default=0.5, help="Loss weight for 6D rotation")
    parser.add_argument("--w-ap", type=float, default=3.0, help="Loss weight for aperture")
    parser.add_argument("--warmup-epochs", type=int, default=5, help="Number of linear warmup epochs")
    parser.add_argument("--use-residual", action="store_true", default=True, help="Train on residual action targets (A - A_prior)")
    parser.add_argument("--no-residual", dest="use_residual", action="store_false", help="Train on raw actions")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("             DP3: 3D DIFFUSION POLICY TRAINING")
    print("=" * 70)
    print(f"Device:          {device} (AMP={args.use_amp and device.type == 'cuda'})")
    if device.type == "cuda":
        print(f"GPU Name:        {torch.cuda.get_device_name(0)}")
        print(f"Total VRAM:      {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    print(f"Data Directory:  {args.data_dir}")
    print(f"Batch Size:      {args.batch_size} | Epochs: {args.epochs} | Horizon: {args.pred_horizon}")
    print("-" * 70)

    # 1. Dataset & DataLoader (Strict Episode-Level Split)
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
    print(f"Train samples:   {train_size} | Val samples: {val_size} (Strict Episode Split)")
    print(f"Use Residual:    {args.use_residual}")

    from models.normalizer import LinearNormalizer
    print("Computing dataset per-step action normalization statistics...")
    act_mean, act_std = full_dataset.get_action_stats(per_step=True)
    normalizer = LinearNormalizer(act_mean, act_std).to(device)

    # 2. Policy Model
    prop_in_dim = 8 if args.obs_horizon >= 2 else 2
    loss_weights = (args.w_pos, args.w_rot, args.w_ap)
    policy = DP3Policy(
        action_dim=10,
        pred_horizon=args.pred_horizon,
        cloud_dim=256,
        prop_dim=64,
        prop_in_dim=prop_in_dim,
        time_dim=128,
        num_train_timesteps=100,
        normalizer=normalizer,
        loss_weights=loss_weights,
        use_residual=args.use_residual,
    ).to(device)

    total_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params / 1e6:.2f}M | Proprio In Dim: {prop_in_dim} | Loss Weights: {loss_weights}")

    # 3. Optimizer & Scaler
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Warmup + Cosine Annealing learning rate schedule
    def get_lr_lambda(epoch_idx):
        if epoch_idx < args.warmup_epochs:
            return float(epoch_idx + 1) / float(max(1, args.warmup_epochs))
        progress = float(epoch_idx - args.warmup_epochs) / float(max(1, args.epochs - args.warmup_epochs))
        return max(0.01, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=get_lr_lambda)
    scaler = torch.amp.GradScaler('cuda', enabled=(args.use_amp and device.type == "cuda"))

    start_epoch = 1
    best_val_loss = float("inf")

    if args.resume:
        resume_path = Path(args.resume)
        if resume_path.exists():
            print(f"Resuming training from checkpoint: {resume_path.resolve()}")
            checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
            policy.load_state_dict(checkpoint["model_state"])
            if "optimizer_state" in checkpoint and checkpoint["optimizer_state"] is not None:
                optimizer.load_state_dict(checkpoint["optimizer_state"])
            start_epoch = checkpoint.get("epoch", 0) + 1
            best_val_loss = checkpoint.get("val_loss", float("inf"))
            for _ in range(start_epoch - 1):
                scheduler.step()
            print(f"Successfully resumed at Epoch {start_epoch} (Prior Best Val Loss: {best_val_loss:.4f}, LR: {scheduler.get_last_lr()[0]:.2e})")
        else:
            print(f"Warning: Specified resume path {args.resume} does not exist. Starting from scratch.")

    # 4. Training Loop
    for epoch in range(start_epoch, args.epochs + 1):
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

        train_loss /= train_size
        scheduler.step()

        # Validation Loss
        policy.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast('cuda', enabled=(args.use_amp and device.type == "cuda")):
                    loss = policy.compute_loss(batch)
                val_loss += loss.item() * len(batch["action"])
        val_loss /= val_size

        dt = time.time() - t0
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"LR: {scheduler.get_last_lr()[0]:.2e} | "
            f"Time: {dt:.1f}s",
            flush=True,
        )

        # Save Best Checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = ckpt_dir / "best_checkpoint.pt"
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
                ckpt_path,
            )

        # Save Latest Checkpoint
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

    print("-" * 70)
    print(f"Training Complete! Best Val Loss: {best_val_loss:.4f}")
    print(f"Checkpoints saved to: {ckpt_dir.resolve()}")


if __name__ == "__main__":
    main()
