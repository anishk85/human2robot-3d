"""Build Stage 2 Demonstration Episodes from Stage 1 Hand Pose Dataset.

Transforms metric hand pose tracking (from stage1_hand_pose_dataset_20261026)
into canonical TCP-frame imitation learning episodes with:
1. Virtual TCP position & orientation (Gram-Schmidt frame from knuckles)
2. Normalised scale-free aperture & grasp contact flag
3. Anatomical 3D hand point cloud observation (N=1024 points)
4. Strict reprojection filtering and velocity jump outlier rejection
5. Clean contiguous demonstration episode segmentation
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Add stage1/src for tcp and refine utilities
STAGE1_SRC = Path(__file__).resolve().parents[2] / "stage1" / "src"
if str(STAGE1_SRC) not in sys.path:
    sys.path.insert(0, str(STAGE1_SRC))

import refine
import tcp

BONES = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Knuckle cross-links & palm base
    (5, 9), (9, 13), (13, 17), (1, 5)
]


def compute_tcp_rot(joints: np.ndarray) -> np.ndarray:
    """Compute (T, 3, 3) rotation matrix from knuckles (Gram-Schmidt orthonormal palm frame)."""
    p_idx = joints[:, 5]   # INDEX_MCP
    p_mid = joints[:, 9]   # MIDDLE_MCP
    p_pky = joints[:, 17]  # PINKY_MCP
    p_wri = joints[:, 0]   # WRIST

    x = p_idx - p_pky
    y = p_mid - p_wri
    x = x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)
    y = y - np.sum(y * x, axis=-1, keepdims=True) * x
    y = y / (np.linalg.norm(y, axis=-1, keepdims=True) + 1e-9)
    z = np.cross(x, y, axis=-1)
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def generate_hand_point_clouds(
    joints: np.ndarray,
    num_points: int = 1024,
    seed: int = 42,
) -> np.ndarray:
    """Generate dense 3D point cloud of hand along bones and palm surface.
    
    Args:
        joints: (T, 21, 3) joint coordinates in camera frame (metres)
        num_points: points per cloud (default: 1024)
        seed: RNG seed
    Returns:
        clouds: (T, num_points, 3) in camera frame
    """
    T = len(joints)
    rng = np.random.default_rng(seed)
    n_bones = len(BONES)
    k_per_bone = max((num_points - 21) // n_bones, 2)

    alphas = np.linspace(0.05, 0.95, k_per_bone, dtype=np.float32)[None, None, :, None]

    p0_idx = [b[0] for b in BONES]
    p1_idx = [b[1] for b in BONES]

    p0 = joints[:, p0_idx, :]  # (T, B, 3)
    p1 = joints[:, p1_idx, :]  # (T, B, 3)

    p0_exp = p0[:, :, None, :]
    vec_exp = (p1 - p0)[:, :, None, :]
    base = p0_exp + alphas * vec_exp

    bone_len = np.linalg.norm(vec_exp, axis=-1, keepdims=True) + 1e-9
    bone_dir = vec_exp / bone_len

    rand_dirs = rng.normal(0, 1, (1, n_bones, k_per_bone, 3)).astype(np.float32)
    perp = rand_dirs - np.sum(rand_dirs * bone_dir, axis=-1, keepdims=True) * bone_dir
    perp = perp / (np.linalg.norm(perp, axis=-1, keepdims=True) + 1e-9)

    radii = np.array(
        [0.012 if b[0] == 0 and b[1] in [1, 5] or b[0] in [5, 9, 13] else 0.008 for b in BONES],
        dtype=np.float32,
    )
    radii = radii[None, :, None, None]
    r_mag = rng.uniform(0.1, 1.0, (1, n_bones, k_per_bone, 1)).astype(np.float32) * radii

    pts_bones = (base + perp * r_mag).reshape(T, -1, 3)
    all_pts = np.concatenate([joints, pts_bones], axis=1)

    if all_pts.shape[1] >= num_points:
        return all_pts[:, :num_points, :].astype(np.float32)
    else:
        pad = all_pts[:, : num_points - all_pts.shape[1], :]
        return np.concatenate([all_pts, pad], axis=1).astype(np.float32)


def process_dataset(
    dataset_dir: Path,
    out_dir: Path,
    min_run_frames: int = 17,
    max_step_m: float = 0.05,
    num_points: int = 1024,
) -> list[Path]:
    """Process all clips in dataset into episodic .npz files."""
    clips_dir = dataset_dir / "dataset_pose" / "clips" if (dataset_dir / "dataset_pose" / "clips").exists() else dataset_dir / "clips"
    if not clips_dir.exists():
        raise FileNotFoundError(f"Clips directory not found in {dataset_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    clip_folders = sorted([d for d in clips_dir.iterdir() if d.is_dir()])
    print(f"Found {len(clip_folders)} clips in {clips_dir}")

    ep_count = 0
    total_frames = 0
    saved_paths: list[Path] = []

    for clip_idx, clip_dir in enumerate(clip_folders):
        npz_file = clip_dir / "hand.npz"
        meta_file = clip_dir / "meta.json"
        if not npz_file.exists():
            continue

        data = np.load(npz_file)
        meta = json.load(open(meta_file)) if meta_file.exists() else {}
        fps = float(meta.get("fps", 30.0))

        joints_cam = data["joints_cam"]  # (T, 21, 3)
        closure = data["closure"]        # (T,)
        v_strict = data["valid_strict"].copy()

        # Compute raw TCP position: midpoint of thumb tip (4) & index tip (8)
        raw_tcp_pos = 0.5 * (joints_cam[:, 4, :] + joints_cam[:, 8, :])

        # Step 1: Reject velocity / teleportation outliers
        v_filtered, _ = refine.reject_velocity_outliers(raw_tcp_pos, v_strict, max_step_m=max_step_m)

        # Step 2: Drop short isolated valid runs
        v_filtered, _ = refine.drop_short_runs(v_filtered, min_run=min_run_frames)

        # Step 3: Find contiguous segments
        diff = np.diff(np.pad(v_filtered.astype(int), (1, 1), "constant"))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]

        for s, e in zip(starts, ends):
            seg_len = e - s
            if seg_len < min_run_frames:
                continue

            seg_joints = joints_cam[s:e].astype(np.float32)
            seg_pos_raw = raw_tcp_pos[s:e].astype(np.float32)
            seg_closure = closure[s:e].astype(np.float32)

            # Smooth TCP position within contiguous segment via OneEuro filter
            filt_p = tcp.OneEuro(freq=fps, mincutoff=1.2, beta=0.25)
            seg_tcp_pos = np.stack([filt_p(p) for p in seg_pos_raw]).astype(np.float32)

            # Compute TCP rotation matrices
            seg_tcp_rot = compute_tcp_rot(seg_joints)

            # Normalised scale-free aperture: thumb-index opening
            seg_ap = np.clip(1.0 - seg_closure, 0.0, 1.0).astype(np.float32)
            seg_grasp = (seg_ap < 0.35).astype(bool)

            # Generate 3D point cloud
            seg_cloud = generate_hand_point_clouds(seg_joints, num_points=num_points, seed=ep_count)

            ep_meta = {
                "clip_id": clip_dir.name,
                "start_frame": int(s),
                "end_frame": int(e),
                "fps": fps,
                "campaign": meta.get("campaign", ""),
                "sensor": meta.get("sensor", ""),
            }

            ep_filename = out_dir / f"ep{ep_count:04d}.npz"
            np.savez_compressed(
                ep_filename,
                tcp_pos=seg_tcp_pos,
                tcp_rot=seg_tcp_rot,
                aperture=seg_ap,
                grasp=seg_grasp,
                cloud=seg_cloud,
                meta=json.dumps(ep_meta),
            )
            saved_paths.append(ep_filename)
            ep_count += 1
            total_frames += seg_len

    print(f"Successfully processed {len(saved_paths)} episodes ({total_frames} frames) into {out_dir}")
    return saved_paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build stage2 episodes from hand pose dataset")
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default="stage1_hand_pose_dataset_20261026",
        help="Path to stage1_hand_pose_dataset_20261026",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="stage2/data/hand_pose",
        help="Path to save stage2 episodes",
    )
    parser.add_argument("--min-len", type=int, default=17)
    parser.add_argument("--num-points", type=int, default=1024)
    args = parser.parse_args()

    process_dataset(
        dataset_dir=Path(args.dataset_dir),
        out_dir=Path(args.out_dir),
        min_run_frames=args.min_len,
        num_points=args.num_points,
    )
