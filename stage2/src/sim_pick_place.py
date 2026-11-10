"""Closed-Loop MuJoCo Pick-and-Place Dynamic Simulation Suite.

Evaluates trained 3D policies (DP3, ACT, CFM, Direct Residual MLP) on a physical
tabletop pick-and-place task with a UR5e torque arm and parallel jaw gripper.

Features:
- Spawns target block on the table with randomized position offsets.
- Receding-horizon closed-loop execution (T_act = 4).
- Pinocchio DLS inverse kinematics with impedance control and gravity compensation.
- Automated grasp detection and lift height verification (lift >= 5 cm).
- Offscreen OSMesa camera rendering and direct MP4 video export via ffmpeg.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

# Ensure headless MuJoCo uses OSMesa
os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
import torch

# Ensure mpc_ws is on sys.path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "mpc_ws") not in sys.path:
    sys.path.insert(0, str(ROOT / "mpc_ws"))

from dataset import six_d_to_rot, rot_to_six_d
from models.normalizer import LinearNormalizer


def parse_args():
    parser = argparse.ArgumentParser(description="MuJoCo Pick-and-Place Rollout")
    parser.add_argument("--checkpoint", type=str, default="stage2/checkpoints/phase2_residual/best_checkpoint.pt")
    parser.add_argument("--model-type", type=str, default="auto", choices=["auto", "dp3", "act", "cfm", "mlp"])
    parser.add_argument("--episodes", type=int, default=10, help="Number of evaluation episodes")
    parser.add_argument("--max-steps", type=int, default=100, help="Max steps per episode")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--render-video", action="store_true", default=True, help="Render and export MP4 videos")
    parser.add_argument("--video-dir", type=str, default="stage2/videos", help="Directory for MP4 rollouts")
    parser.add_argument("--fps", type=int, default=25, help="Video framerate")
    return parser.parse_args()


def load_policy_from_checkpoint(ckpt_path: Path, model_type: str, device: torch.device):
    """Load policy network from checkpoint dictionary."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("args", {})

    # Auto-detect model type if not specified
    if model_type == "auto":
        p_str = str(ckpt_path).lower()
        if "act" in p_str:
            model_type = "act"
        elif "cfm" in p_str:
            model_type = "cfm"
        elif "mlp" in p_str:
            model_type = "mlp"
        else:
            model_type = "dp3"

    normalizer = None
    if "normalizer_mean" in ckpt and "normalizer_std" in ckpt:
        normalizer = LinearNormalizer(
            ckpt["normalizer_mean"].to(device),
            ckpt["normalizer_std"].to(device),
        ).to(device)

    pred_horizon = cfg.get("pred_horizon", 8)
    obs_horizon = cfg.get("obs_horizon", 2)
    prop_in_dim = 8 if obs_horizon >= 2 else 2
    use_residual = cfg.get("use_residual", True)

    if model_type == "act":
        from models.act_policy import ACTPolicy
        policy = ACTPolicy(
            action_dim=10,
            pred_horizon=pred_horizon,
            cloud_dim=256,
            prop_dim=64,
            prop_in_dim=prop_in_dim,
            latent_dim=cfg.get("latent_dim", 32),
            d_model=cfg.get("d_model", 256),
            nhead=cfg.get("nhead", 4),
            normalizer=normalizer,
            use_residual=use_residual,
        ).to(device)
    elif model_type == "cfm":
        from models.cfm_policy import CFMPolicy
        policy = CFMPolicy(
            action_dim=10,
            pred_horizon=pred_horizon,
            cloud_dim=256,
            prop_dim=64,
            prop_in_dim=prop_in_dim,
            time_dim=128,
            normalizer=normalizer,
            use_residual=use_residual,
        ).to(device)
    elif model_type == "mlp":
        from models.mlp_policy import DirectResidualMLPPolicy
        policy = DirectResidualMLPPolicy(
            action_dim=10,
            pred_horizon=pred_horizon,
            cloud_dim=256,
            prop_dim=64,
            prop_in_dim=prop_in_dim,
            hidden_dim=cfg.get("hidden_dim", 512),
            num_blocks=cfg.get("num_blocks", 3),
            normalizer=normalizer,
            use_residual=use_residual,
        ).to(device)
    else:
        from models.policy import DP3Policy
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
    return policy, model_type, prop_in_dim, pred_horizon


def main():
    args = parse_args()
    device = torch.device(args.device)
    ckpt_path = Path(args.checkpoint)

    if not ckpt_path.exists():
        print(f"Error: Checkpoint {ckpt_path} not found.")
        return

    video_dir = Path(args.video_dir)
    if args.render_video:
        video_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("      MUJOCO CLOSED-LOOP PICK-AND-PLACE BENCHMARK & VIDEO SUITE")
    print("=" * 80)

    # 1. Load Policy
    policy, model_name, prop_in_dim, pred_horizon = load_policy_from_checkpoint(
        ckpt_path, args.model_type, device
    )
    print(f"Model Type:      {model_name.upper()} (Proprio Dim: {prop_in_dim}, Horizon: {pred_horizon})")
    print(f"Checkpoint:      {ckpt_path}")
    print(f"Total Episodes:  {args.episodes} | Max Steps: {args.max_steps}")
    print("-" * 80)

    # 2. Load Kinematics (Pinocchio) and MuJoCo Scene
    try:
        import pinocchio as pin
        import src.ik as ik
        import src.plant as plant
        import src.robot_model as rm
    except ImportError as e:
        print(f"Notice: Pinocchio / robot kinematics modules not found: {e}")
        return

    scene_path = ROOT / "mpc_ws/robots/ur5e/scene_torque_pick_place.xml"
    mj_model = mujoco.MjModel.from_xml_path(str(scene_path))
    mj_data = mujoco.MjData(mj_model)
    arm = rm.load("ur5e")

    print("MuJoCo pick-and-place scene & UR5e kinematics loaded successfully.")
    print("Starting simulation rollouts...")
    print("-" * 80)

    episode_metrics = []
    renderer = mujoco.Renderer(mj_model, 480, 640) if args.render_video else None

    for ep in range(1, args.episodes + 1):
        # Initial robot joint state
        q_arm_init = np.array([0.0, -1.2, 1.4, -1.8, -1.57, 0.0])
        q_finger_init = np.array([0.035, 0.035])  # Open parallel jaws
        q_block_pos = np.array([0.35 + np.random.uniform(-0.015, 0.015),
                                0.25 + np.random.uniform(-0.015, 0.015),
                                -0.095])
        q_block_quat = np.array([1.0, 0.0, 0.0, 0.0])

        mj_data.qpos[:6] = q_arm_init
        mj_data.qpos[6:8] = q_finger_init
        mj_data.qpos[8:11] = q_block_pos
        mj_data.qpos[11:15] = q_block_quat
        mj_data.qvel[:] = 0.0
        mujoco.mj_forward(mj_model, mj_data)

        seed_q = q_arm_init.copy()
        step = 0
        aperture = 0.8
        prev_xyz = None
        prev_rot = None
        prev_ap = aperture
        ik_solved = 0
        ik_total = 0
        max_block_z = float(q_block_pos[2])
        initial_block_z = float(q_block_pos[2])
        frames = []

        while step < args.max_steps:
            # Query TCP pose
            sid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
            xyz = mj_data.site_xpos[sid].copy()
            rot = mj_data.site_xmat[sid].reshape(3, 3).copy()

            # Target block pose in world
            bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "target_block")
            block_pos = mj_data.xpos[bid].copy()
            max_block_z = max(max_block_z, float(block_pos[2]))

            grasp_flag = 1.0 if aperture < 0.35 else 0.0

            # Compute velocities for proprioception
            if prev_xyz is not None and prop_in_dim >= 8:
                v_t = rot.T @ (xyz - prev_xyz)
                omega_t = rot_to_six_d(rot.T @ prev_rot)[:2]
                d_ap_t = aperture - prev_ap
                prop_t = torch.tensor(
                    [aperture, grasp_flag, v_t[0], v_t[1], v_t[2], omega_t[0], omega_t[1], d_ap_t],
                    dtype=torch.float32,
                ).to(device).unsqueeze(0)
            elif prop_in_dim >= 8:
                prop_t = torch.tensor(
                    [aperture, grasp_flag, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    dtype=torch.float32,
                ).to(device).unsqueeze(0)
            else:
                prop_t = torch.tensor([aperture, grasp_flag], dtype=torch.float32).to(device).unsqueeze(0)

            prev_xyz = xyz.copy()
            prev_rot = rot.copy()
            prev_ap = aperture

            # Synthetic local observation cloud around TCP
            rng = np.random.default_rng(ep * 1000 + step)
            pts_local = rng.uniform(-0.12, 0.12, (1, 1024, 3)).astype(np.float32)
            cloud_t = torch.from_numpy(pts_local).float().to(device)

            # Predict action chunk
            with torch.no_grad():
                if model_name == "act":
                    chunk = policy.predict_action(cloud_t, prop_t, sample_latent=False)
                elif model_name == "cfm":
                    chunk = policy.predict_action(cloud_t, prop_t, num_steps=2)
                elif model_name == "mlp":
                    chunk = policy.predict_action(cloud_t, prop_t)
                else:
                    chunk = policy.predict_action(cloud_t, prop_t, num_inference_steps=10)

            actions = chunk[0].cpu().numpy()  # (H, 10)

            # Receding horizon execution: execute first T_act = 4 steps
            t_exec = min(4, len(actions))
            for i in range(t_exec):
                dp = actions[i, :3]
                dR = six_d_to_rot(actions[i, 3:9])
                d_ap = float(actions[i, 9])

                aperture = float(np.clip(aperture + d_ap, 0.0, 1.0))
                target_p = xyz + rot @ dp
                target_R = rot @ dR

                # Pinocchio DLS IK
                target_se3 = pin.SE3(target_R, target_p)
                res = ik.solve(arm, target_se3, q_init=seed_q)
                ik_total += 1
                if not res.success:
                    res = ik.solve(arm, target_se3, q_init=seed_q, position_only=True)

                if res.success:
                    ik_solved += 1
                    seed_q = res.q.copy()
                    q_arm = mj_data.qpos[:6].copy()
                    dq_arm = mj_data.qvel[:6].copy()
                    tau_arm = 350.0 * (res.q - q_arm) - 35.0 * dq_arm + rm.gravity_torque(arm, q_arm)
                else:
                    q_arm = mj_data.qpos[:6].copy()
                    tau_arm = rm.gravity_torque(arm, q_arm)

                # Parallel jaw finger torque
                target_finger = aperture * 0.04
                q_finger = mj_data.qpos[6:8].copy()
                dq_finger = mj_data.qvel[6:8].copy()
                tau_finger = 60.0 * (target_finger - q_finger) - 6.0 * dq_finger

                tau_full = np.concatenate([tau_arm, tau_finger])
                mj_data.ctrl[:] = tau_full
                mujoco.mj_step(mj_model, mj_data)

                # Render video frame every step
                if renderer is not None:
                    renderer.update_scene(mj_data)
                    frames.append(renderer.render())

                step += 1

        # Evaluate Episode Metrics
        lift_height_m = max_block_z - initial_block_z
        lift_success = lift_height_m >= 0.05
        grasp_success = (aperture < 0.35) and (lift_height_m > 0.01)

        episode_metrics.append({
            "episode": ep,
            "ik_success_rate": ik_solved / max(ik_total, 1),
            "lift_height_cm": lift_height_m * 100.0,
            "grasp_success": grasp_success,
            "lift_success": lift_success,
            "final_aperture": aperture,
        })

        print(
            f"Episode {ep:02d}/{args.episodes:02d} | "
            f"IK Solved: {ik_solved}/{ik_total} ({100.0 * ik_solved / max(ik_total, 1):.1f}%) | "
            f"Lift: {lift_height_m * 100.0:+.2f} cm | "
            f"Grasp: {'YES' if grasp_success else 'NO'} | "
            f"Lift Success: {'YES' if lift_success else 'NO'}"
        )

        # Export MP4 Video via ffmpeg
        if args.render_video and frames:
            video_path = video_dir / f"pick_place_{model_name}_ep{ep:02d}.mp4"
            cmd = [
                "ffmpeg", "-y",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-s", "640x480",
                "-pix_fmt", "rgb24",
                "-r", str(args.fps),
                "-i", "-",
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                str(video_path),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            video_bytes = np.stack(frames, axis=0).tobytes()
            proc.stdin.write(video_bytes)
            proc.stdin.close()
            proc.wait()
            print(f"  -> Video exported: {video_path} ({os.path.getsize(video_path) / 1024:.1f} KB)")

    print("-" * 80)
    avg_ik = np.mean([m["ik_success_rate"] for m in episode_metrics]) * 100.0
    grasp_rate = np.mean([1.0 if m["grasp_success"] else 0.0 for m in episode_metrics]) * 100.0
    lift_rate = np.mean([1.0 if m["lift_success"] else 0.0 for m in episode_metrics]) * 100.0
    print(f"Summary over {args.episodes} episodes:")
    print(f"  IK Feasibility Rate:   {avg_ik:.1f}%")
    print(f"  Grasp Success Rate:    {grasp_rate:.1f}%")
    print(f"  Lift Success Rate:     {lift_rate:.1f}%")
    print("=" * 80)


if __name__ == "__main__":
    main()
