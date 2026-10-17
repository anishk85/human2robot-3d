"""Procedural pick-and-place episodes, in the same format stage 1 produces.

Purpose: make everything downstream testable before a single real video is processed. The
generator emits a raw scene cloud plus a virtual-TCP trajectory, so representation adapters
and the policy can be exercised and regression-tested on known ground truth.

Episode phases: approach above the object, descend, close the gripper, lift, traverse to the
target, descend, open. The object is rigidly carried while the grasp flag is set, which is the
same assumption the contact latch makes on real data.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class Episode:
    tcp_pos: np.ndarray        # (T,3) world metres
    tcp_rot: np.ndarray        # (T,3,3)
    aperture: np.ndarray       # (T,)
    grasp: np.ndarray          # (T,) bool
    cloud: np.ndarray          # (T,N,3) world-frame scene points, object already moved
    obj_pos: np.ndarray        # (T,3) object centre, for diagnostics
    meta: dict


def _box_points(centre: np.ndarray, size: np.ndarray, n: int, rng) -> np.ndarray:
    """Points on the surface of an axis-aligned box: cheap stand-in for a depth-camera view."""
    pts = rng.uniform(-0.5, 0.5, (n, 3)) * size
    face = rng.integers(0, 3, n)
    sign = rng.choice([-0.5, 0.5], n)
    pts[np.arange(n), face] = sign * size[face]
    return (pts + centre).astype(np.float32)


def _plane_points(n: int, extent: float, z: float, rng) -> np.ndarray:
    xy = rng.uniform(-extent, extent, (n, 2))
    return np.concatenate([xy, np.full((n, 1), z)], 1).astype(np.float32)


def _slerp_frames(n: int, rng) -> np.ndarray:
    """A gently varying approach orientation: z axis points down, with small random tilt."""
    tilt = rng.normal(0, 0.12, 3)
    R = np.eye(3)
    axis = tilt / (np.linalg.norm(tilt) + 1e-9)
    ang = np.linalg.norm(tilt)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = R + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
    down = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)   # z axis points at the table
    return np.repeat((R @ down)[None], n, 0).astype(np.float32)


def make_episode(seed: int = 0, n_scene: int = 3000, table_z: float = 0.0,
                 fps: int = 30) -> Episode:
    rng = np.random.default_rng(seed)
    obj0 = np.array([rng.uniform(-0.15, 0.15), rng.uniform(-0.10, 0.10), table_z + 0.03], np.float32)
    tgt = np.array([rng.uniform(-0.20, 0.20), rng.uniform(-0.15, 0.15), table_z + 0.03], np.float32)
    while np.linalg.norm(tgt[:2] - obj0[:2]) < 0.12:
        tgt[:2] = rng.uniform(-0.2, 0.2, 2)
    obj_size = np.array([0.05, 0.05, 0.06], np.float32)

    # phase lengths in frames
    ph = dict(approach=14, descend=8, close=5, lift=8, move=18, place=8, release=5)
    T = sum(ph.values())

    above = obj0 + np.array([0, 0, 0.14], np.float32)
    grasp_p = obj0 + np.array([0, 0, 0.015], np.float32)
    lift_p = grasp_p + np.array([0, 0, 0.12], np.float32)
    over_tgt = tgt + np.array([0, 0, 0.14], np.float32)
    place_p = tgt + np.array([0, 0, 0.015], np.float32)

    def lerp(a, b, n, ease=True):
        t = np.linspace(0, 1, n, dtype=np.float32)[:, None]
        if ease:
            t = 3 * t**2 - 2 * t**3                       # smoothstep: no velocity jumps
        return (a[None] * (1 - t) + b[None] * t).astype(np.float32)

    start = above + rng.normal(0, 0.05, 3).astype(np.float32) + np.array([0, 0, 0.08], np.float32)
    pos = np.concatenate([
        lerp(start, above, ph["approach"]),
        lerp(above, grasp_p, ph["descend"]),
        np.repeat(grasp_p[None], ph["close"], 0),
        lerp(grasp_p, lift_p, ph["lift"]),
        lerp(lift_p, over_tgt, ph["move"]),
        lerp(over_tgt, place_p, ph["place"]),
        np.repeat(place_p[None], ph["release"], 0),
    ], 0)

    ap = np.concatenate([
        np.ones(ph["approach"] + ph["descend"], np.float32),
        np.linspace(1, 0.05, ph["close"], dtype=np.float32),
        np.full(ph["lift"] + ph["move"] + ph["place"], 0.05, np.float32),
        np.linspace(0.05, 1, ph["release"], dtype=np.float32),
    ])
    grasp = ap < 0.35
    rot = _slerp_frames(T, rng)

    # object rides with the TCP while grasped
    obj_pos = np.repeat(obj0[None], T, 0).copy()
    held = np.flatnonzero(grasp)
    if held.size:
        first = held[0]
        offset = obj0 - pos[first]
        obj_pos[held] = pos[held] + offset
        obj_pos[held[-1] + 1:] = obj_pos[held[-1]]

    table = _plane_points(n_scene // 2, 0.45, table_z, rng)
    distractor_c = np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), table_z + 0.04], np.float32)
    distractor = _box_points(distractor_c, np.array([0.06, 0.06, 0.08], np.float32), n_scene // 6, rng)
    obj_local = _box_points(np.zeros(3, np.float32), obj_size, n_scene // 3, rng)

    cloud = np.empty((T, len(table) + len(distractor) + len(obj_local), 3), np.float32)
    for t in range(T):
        cloud[t] = np.concatenate([table, distractor, obj_local + obj_pos[t]], 0)

    return Episode(pos.astype(np.float32), rot, ap, grasp, cloud, obj_pos.astype(np.float32),
                   dict(seed=seed, fps=fps, obj0=obj0.tolist(), target=tgt.tolist(),
                        obj_size=obj_size.tolist(), phases=ph))


def save(ep: Episode, path) -> None:
    d = {k: v for k, v in asdict(ep).items() if k != "meta"}
    np.savez_compressed(path, **d, meta=np.array(str(ep.meta)))


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    a = argparse.ArgumentParser(); a.add_argument("--n", type=int, default=64)
    a.add_argument("--out", default="../data/synth"); args = a.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    for i in range(args.n):
        ep = make_episode(seed=i)
        save(ep, out / f"ep{i:04d}.npz")
    print(f"wrote {args.n} episodes to {out} | T={len(ep.tcp_pos)} cloud={ep.cloud.shape[1]} pts")
