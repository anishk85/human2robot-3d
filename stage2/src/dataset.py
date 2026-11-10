"""Dataset & Data Loading for 3D Policy Training (DP3).

Handles:
1. Loading procedural synthetic episodes (synth_episodes.py) and real demonstrations (stage1.npz).
2. Transforming scene point clouds into canonical TCP coordinates.
3. Subsampling to fixed N=1024 points via Farthest Point Sampling (FPS) or spatial voxel grid.
4. Action chunking over prediction horizon H=16:
   Delta translation (3), Delta 6D rotation (6), Delta aperture (1).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


def rot_to_six_d(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to 6D continuous representation."""
    return R[:, :2].T.reshape(-1)


def six_d_to_rot(v: np.ndarray) -> np.ndarray:
    """Gram-Schmidt orthogonalization from 6D vector to 3x3 rotation matrix."""
    a, b = v[:3], v[3:]
    x = a / (np.linalg.norm(a) + 1e-9)
    y = b - np.dot(b, x) * x
    y = y / (np.linalg.norm(y) + 1e-9)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def sample_points(pts: np.ndarray, num_points: int = 1024, rng=None) -> np.ndarray:
    """Subsample or pad point cloud to exactly num_points."""
    if rng is None:
        rng = np.random.default_rng()
    n = len(pts)
    if n == 0:
        return np.zeros((num_points, 3), dtype=np.float32)
    if n >= num_points:
        idx = rng.choice(n, num_points, replace=False)
        return pts[idx].astype(np.float32)
    idx = rng.choice(n, num_points, replace=True)
    return pts[idx].astype(np.float32)


class RobotDemonstrationDataset(Dataset):
    """PyTorch Dataset for 3D Action Chunk Policy Learning."""

    def __init__(
        self,
        data_dir: str | Path,
        pred_horizon: int = 8,
        obs_horizon: int = 2,
        use_residual: bool = False,
        use_object_context: bool = False,
        num_points: int = 1024,
        interaction_radius: float = 0.18,
        augment: bool = False,
        seed: int = 42,
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.pred_horizon = pred_horizon
        self.obs_horizon = obs_horizon
        self.use_residual = use_residual
        self.use_object_context = use_object_context
        self.num_points = num_points
        self.interaction_radius = interaction_radius
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        # Discover all .npz episode files
        self.episode_files = sorted(list(self.data_dir.glob("*.npz")))
        if not self.episode_files:
            # Check for episodes subdirectory or symlink
            if (self.data_dir / "episodes").exists():
                self.episode_files = sorted(list((self.data_dir / "episodes").glob("*.npz")))
            elif (self.data_dir / "dataset_pose" / "clips").exists() or (self.data_dir / "clips").exists():
                # Discovered raw hand pose dataset: build episodes into episodes/ if needed
                ep_dir = self.data_dir / "episodes"
                if not ep_dir.exists() or not list(ep_dir.glob("*.npz")):
                    print(f"Discovered raw hand pose dataset in {self.data_dir}. Processing into episodes...")
                    try:
                        from build_hand_episodes import process_dataset
                    except ImportError:
                        from .build_hand_episodes import process_dataset
                    process_dataset(self.data_dir, ep_dir, min_run_frames=pred_horizon + 1, num_points=num_points)
                self.episode_files = sorted(list(ep_dir.glob("*.npz")))

        if not self.episode_files:
            raise FileNotFoundError(f"No .npz episode files found in {self.data_dir}")

        # Index valid (episode_idx, frame_idx) pairs where a full action chunk exists
        self.samples: list[tuple[int, int]] = []
        self.episodes: list[dict[str, np.ndarray]] = []

        print(f"Loading {len(self.episode_files)} episodes from {self.data_dir}...")
        for ep_idx, ep_path in enumerate(self.episode_files):
            data = np.load(ep_path)
            # Support both synthetic format and stage1 export format
            tcp_pos = data["tcp_pos"].astype(np.float32)
            
            if "tcp_rot" in data:
                tcp_rot = data["tcp_rot"].astype(np.float32)
            elif "tcp_rot6d" in data:
                tcp_rot = np.stack([six_d_to_rot(r) for r in data["tcp_rot6d"]]).astype(np.float32)
            else:
                tcp_rot = np.repeat(np.eye(3)[None], len(tcp_pos), axis=0).astype(np.float32)

            aperture = data["aperture"].astype(np.float32)
            grasp = data["grasp"].astype(np.float32) if "grasp" in data else (aperture < 0.35).astype(np.float32)
            cloud = data["cloud"].astype(np.float32)

            ep_len = len(tcp_pos)
            self.episodes.append({
                "pos": tcp_pos,
                "rot": tcp_rot,
                "ap": aperture,
                "grasp": grasp,
                "cloud": cloud,
            })

            # Create sliding window samples up to ep_len - pred_horizon
            for t in range(ep_len - pred_horizon):
                self.samples.append((ep_idx, t))

        print(f"Dataset indexed: {len(self.episodes)} episodes, {len(self.samples)} training sample pairs.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep_idx, t = self.samples[idx]
        ep = self.episodes[ep_idx]

        # Current frame state
        p_t = ep["pos"][t].astype(np.float64)
        R_t = ep["rot"][t].astype(np.float64)
        ap_t = ep["ap"][t]
        g_t = ep["grasp"][t]

        # 1. Transform scene points to canonical TCP frame
        raw_cloud = ep["cloud"][t].astype(np.float64)  # (N_raw, 3)
        # q = R_t^T @ (pts - p_t)
        local_pts = (raw_cloud - p_t) @ R_t
        # Filter within interaction sphere
        dist = np.linalg.norm(local_pts, axis=1)
        valid_mask = dist < self.interaction_radius
        filtered_pts = local_pts[valid_mask]

        # Sample to fixed num_points
        cloud_pts = sample_points(filtered_pts, self.num_points, self.rng)

        # 2. Data Augmentation (if enabled)
        if self.augment:
            # Random jitter
            cloud_pts += self.rng.normal(0, 0.002, cloud_pts.shape).astype(np.float32)
            # Random point dropout
            drop_mask = self.rng.random(len(cloud_pts)) > 0.1
            if drop_mask.sum() > 10:
                cloud_pts = sample_points(cloud_pts[drop_mask], self.num_points, self.rng)

        # 3. Compute Action Chunk over Horizon H=pred_horizon
        actions = []
        for tau in range(t + 1, t + 1 + self.pred_horizon):
            p_tau = ep["pos"][tau].astype(np.float64)
            R_tau = ep["rot"][tau].astype(np.float64)
            ap_tau = ep["ap"][tau]

            # Relative motion in frame t:
            dp = R_t.T @ (p_tau - p_t)
            dR = R_t.T @ R_tau
            dR_6d = rot_to_six_d(dR)
            d_ap = ap_tau - ap_t

            action_vec = np.concatenate([dp, dR_6d, [d_ap]]).astype(np.float32)
            actions.append(action_vec)

        action_chunk = np.stack(actions, axis=0)  # (H, 10)

        # 4. Proprioception & Kinematic Velocity Conditioning (obs_horizon >= 2)
        if self.obs_horizon >= 2:
            if t > 0:
                p_prev = ep["pos"][t - 1].astype(np.float64)
                R_prev = ep["rot"][t - 1].astype(np.float64)
                ap_prev = ep["ap"][t - 1]
                v_t = (R_t.T @ (p_t - p_prev)).astype(np.float32)
                dR_prev = R_t.T @ R_prev
                omega_t = rot_to_six_d(dR_prev)[:2].astype(np.float32)
                d_ap_t = np.array([ap_t - ap_prev], dtype=np.float32)
            else:
                v_t = np.zeros(3, dtype=np.float32)
                omega_t = np.zeros(2, dtype=np.float32)
                d_ap_t = np.zeros(1, dtype=np.float32)
            proprio = np.concatenate([[ap_t, g_t], v_t, omega_t, d_ap_t]).astype(np.float32)
        else:
            proprio = np.array([ap_t, g_t], dtype=np.float32)

        # 5. Damped Kinematic Prior & Residual Action Target
        kin_prior = np.zeros_like(action_chunk)
        kin_prior[:, 3:9] = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        if self.obs_horizon >= 2:
            gamma = 0.88
            for h in range(self.pred_horizon):
                decay_sum = sum(gamma ** k for k in range(h + 1))
                kin_prior[h, :3] = v_t * decay_sum

        target_action = action_chunk - kin_prior if self.use_residual else action_chunk

        # 6. Target Object Context (Phase 4 / R3)
        grasp_idx = np.argmin(ep["ap"])
        p_obj = ep["pos"][grasp_idx].astype(np.float64)
        R_obj = ep["rot"][grasp_idx].astype(np.float64)
        rel_p_obj = (R_t.T @ (p_obj - p_t)).astype(np.float32)
        rel_R_obj = rot_to_six_d(R_t.T @ R_obj).astype(np.float32)
        obj_token = np.concatenate([rel_p_obj, rel_R_obj]).astype(np.float32)  # (9,)

        if self.use_object_context:
            proprio = np.concatenate([proprio, obj_token]).astype(np.float32)  # (17,)

        return {
            "cloud": torch.from_numpy(cloud_pts).float(),
            "proprio": torch.from_numpy(proprio).float(),
            "obj_token": torch.from_numpy(obj_token).float(),
            "action": torch.from_numpy(target_action).float(),
            "raw_action": torch.from_numpy(action_chunk).float(),
            "kin_prior": torch.from_numpy(kin_prior).float(),
        }

    def get_action_stats(self, per_step: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute dataset-wide mean and std for the 10D action vector.
        
        Args:
            per_step: If True, computes per-horizon-step stats shape (H, 10).
                      If False, computes aggregate stats shape (10,).
        """
        all_actions = []
        for i in range(len(self.samples)):
            all_actions.append(self[i]["action"].numpy())
        if per_step:
            arr = np.stack(all_actions, axis=0)  # (total_chunks, H, 10)
            mean = torch.from_numpy(arr.mean(axis=0)).float()  # (H, 10)
            std = torch.from_numpy(arr.std(axis=0)).float()    # (H, 10)
        else:
            arr = np.concatenate(all_actions, axis=0)  # (total_chunks * H, 10)
            mean = torch.from_numpy(arr.mean(axis=0)).float()  # (10,)
            std = torch.from_numpy(arr.std(axis=0)).float()    # (10,)
        return mean, std

    def split_by_episode(self, val_split: float = 0.15, seed: int = 42):
        """Partition dataset into training and validation Subsets at whole-episode boundaries.
        Prevents frame overlap and intra-demonstration data leakage.
        """
        rng = np.random.default_rng(seed)
        n_episodes = len(self.episodes)
        n_val = max(int(n_episodes * val_split), 1)
        shuffled_eps = rng.permutation(n_episodes)
        val_ep_indices = set(shuffled_eps[:n_val].tolist())
        train_ep_indices = set(shuffled_eps[n_val:].tolist())

        train_sample_idx = [i for i, (ep_idx, _) in enumerate(self.samples) if ep_idx in train_ep_indices]
        val_sample_idx = [i for i, (ep_idx, _) in enumerate(self.samples) if ep_idx in val_ep_indices]

        from torch.utils.data import Subset
        return Subset(self, train_sample_idx), Subset(self, val_sample_idx)
