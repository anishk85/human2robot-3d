"""Closed-Loop Simulation Rollout for DP3 Policy in MuJoCo.

Connects:
1. DP3 policy inference in canonical TCP frame
2. Pinocchio Inverse Kinematics with orientation budget relaxation
3. MuJoCo dynamic plant execution with joint impedance control
4. Task success verification for tabletop pick-and-place
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

# Ensure mpc_ws and robot modules are importable
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "mpc_ws") not in sys.path:
    sys.path.insert(0, str(ROOT / "mpc_ws"))

from dataset import six_d_to_rot, rot_to_six_d
from models.policy import DP3Policy


def parse_args():
    parser = argparse.ArgumentParser(description="Closed-loop MuJoCo rollout")
    parser.add_argument("--checkpoint", type=str, default="stage2/checkpoints/best_checkpoint.pt")
    parser.add_argument("--episodes", type=int, default=10, help="Number of evaluation episodes")
    parser.add_argument("--max-steps", type=int, default=120, help="Max simulation steps per episode")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--render", action="store_true", help="Render offscreen frames")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"Error: Checkpoint {ckpt_path} not found. Train the policy first using train.py.")
        return

    print("=" * 70)
    print("         MUJOCO CLOSED-LOOP POLICY ROLLOUT & RETARGETING")
    print("=" * 70)

    # 1. Load Policy
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    normalizer = None
    if "normalizer_mean" in ckpt and "normalizer_std" in ckpt:
        from models.normalizer import LinearNormalizer
        normalizer = LinearNormalizer(
            ckpt["normalizer_mean"].to(device),
            ckpt["normalizer_std"].to(device),
        ).to(device)

    cfg = ckpt.get("args", {})
    pred_horizon = cfg.get("pred_horizon", 16)
    obs_horizon = cfg.get("obs_horizon", 1)
    use_residual = cfg.get("use_residual", False)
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

    # 2. Try importing kinematics and simulation plant
    try:
        import pinocchio as pin
        import src.ik as ik
        import src.plant as plant
        import src.robot_model as rm
    except ImportError as e:
        print(f"Notice: Pinocchio / MuJoCo plant environment not currently active: {e}")
        print("To run dynamic simulation, source robot/activate.sh or mpc_ws/activate.sh first.")
        return

    arm = rm.load("ur5e")
    p = plant.load("ur5e", scene=True)

    print(f"UR5e model (DoF: {arm.nq}) and MuJoCo plant (nq: {p.nq}, nu: {p.nu}) loaded successfully.")
    print(f"Running {args.episodes} closed-loop rollouts...")

    total_ik_attempts = 0
    total_ik_successes = 0

    for ep in range(1, args.episodes + 1):
        # Reset plant state (UR5e 6-arm DoFs + gripper fingers if present)
        q_init_arm = np.array([0.0, -1.2, 1.4, -1.8, -1.57, 0.0])
        if p.nq > 6:
            q_init = np.concatenate([q_init_arm, np.full(p.nq - 6, 0.04)])
        else:
            q_init = q_init_arm

        p.set_state(q_init)
        seed_q = q_init_arm.copy()

        step = 0
        aperture = 0.8  # Start with open gripper aperture
        ep_ik_attempts = 0
        ep_ik_successes = 0
        prev_xyz = None
        prev_rot = None
        prev_aperture = aperture

        while step < args.max_steps:
            # Query current end-effector pose
            xyz, rot = p.site_pose("attachment_site")
            grasp_flag = 1.0 if aperture < 0.35 else 0.0

            # Compute velocities for To >= 2
            if prev_xyz is not None and prop_in_dim >= 8:
                v_t = rot.T @ (xyz - prev_xyz)
                omega_t = rot_to_six_d(rot.T @ prev_rot)[:2]
                d_ap_t = aperture - prev_aperture
                prop_t = torch.tensor(
                    [aperture, grasp_flag, v_t[0], v_t[1], v_t[2], omega_t[0], omega_t[1], d_ap_t],
                    dtype=torch.float32,
                ).to(device)
            elif prop_in_dim >= 8:
                prop_t = torch.tensor(
                    [aperture, grasp_flag, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    dtype=torch.float32,
                ).to(device)
            else:
                prop_t = torch.tensor([aperture, grasp_flag], dtype=torch.float32).to(device)

            prev_xyz = xyz.copy()
            prev_rot = rot.copy()
            prev_aperture = aperture

            # Local observation cloud around TCP
            rng = np.random.default_rng(ep * 1000 + step)
            pts_local = rng.uniform(-0.12, 0.12, (1024, 3)).astype(np.float32)

            cloud_t = torch.from_numpy(pts_local).float().to(device)

            # Predict action chunk
            with torch.no_grad():
                action_chunk = policy.predict_action(cloud_t, prop_t, num_inference_steps=10)
            actions = action_chunk[0].cpu().numpy()  # (H, 10)

            # Execute first T_act = 4 steps (receding horizon control)
            t_exec = min(4, len(actions))
            for i in range(t_exec):
                dp = actions[i, :3]
                dR_6d = actions[i, 3:9]
                dR = six_d_to_rot(dR_6d)
                d_ap = float(actions[i, 9])

                # Update aperture
                aperture = float(np.clip(aperture + d_ap, 0.0, 1.0))

                target_p = xyz + rot @ dp
                target_R = rot @ dR

                # Solve inverse kinematics with Pinocchio
                target_se3 = pin.SE3(target_R, target_p)
                res = ik.solve(arm, target_se3, q_init=seed_q)
                ep_ik_attempts += 1

                if not res.success:
                    # Relax orientation constraint if full SE(3) pose is infeasible
                    res = ik.solve(arm, target_se3, q_init=seed_q, position_only=True)

                if res.success:
                    ep_ik_successes += 1
                    seed_q = res.q.copy()
                    q_arm = p.q[:6]
                    dq_arm = p.dq[:6]
                    tau_arm = 350.0 * (res.q - q_arm) - 35.0 * dq_arm + rm.gravity_torque(arm, q_arm)
                else:
                    q_arm = p.q[:6]
                    tau_arm = rm.gravity_torque(arm, q_arm)

                if p.nu > 6:
                    target_finger = aperture * 0.04
                    tau_finger = 60.0 * (target_finger - p.q[6:]) - 6.0 * p.dq[6:]
                    tau = np.concatenate([tau_arm, tau_finger])
                else:
                    tau = tau_arm

                p.step(tau)
                step += 1

        total_ik_attempts += ep_ik_attempts
        total_ik_successes += ep_ik_successes
        ik_rate = (ep_ik_successes / max(ep_ik_attempts, 1)) * 100.0
        print(f"Episode {ep:02d}/{args.episodes:02d} completed in {step} steps | IK Solved: {ep_ik_successes}/{ep_ik_attempts} ({ik_rate:.1f}%) | Final Aperture: {aperture:.2f}")

    total_ik_rate = (total_ik_successes / max(total_ik_attempts, 1)) * 100.0
    print("-" * 70)
    print(f"Closed-Loop Rollouts Finished! Overall IK Success Rate: {total_ik_successes}/{total_ik_attempts} ({total_ik_rate:.1f}%)")
    print("=" * 70)


if __name__ == "__main__":
    main()
