"""Sanity tests for the object-centric MuJoCo env and replay baselines.

Run: MUJOCO_GL=egl python -m pytest stage2/tests/test_oc_env.py -q   (from repo root)
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oc.env import PickPlaceEnv, fps, placements  # noqa: E402
from oc.replay import Skill, densify, execute, wilson  # noqa: E402


@pytest.fixture(scope="module")
def env():
    return PickPlaceEnv("cardbox", seed=0)


def test_cloud_sees_object_and_goal(env):
    obs = env.reset(obj_xy=(0.05, 0.5), obj_yaw=0.2, goal_xy=(-0.15, 0.45))
    assert obs.cloud.shape == (512, 3)
    assert obs.cloud[:, 2].min() > 0.0          # table removed by the crop
    p, _ = env.object_pose()
    assert (np.linalg.norm(obs.cloud[:, :2] - p[:2], axis=1) < 0.1).sum() > 50
    assert (np.linalg.norm(obs.cloud[:, :2] - env.goal()[:2], axis=1) < 0.04).sum() > 5


def test_cloud_changes_with_placement(env):
    a = env.reset(obj_xy=(0.05, 0.5), goal_xy=(-0.15, 0.45)).cloud
    b = env.reset(obj_xy=(0.25, 0.6), goal_xy=(-0.15, 0.45)).cloud
    assert abs(a[:, 0].mean() - b[:, 0].mean()) > 0.02


def test_oracle_succeeds_and_blind_fails(env):
    sk = Skill()
    ok, _ = execute(env, sk, (0.05, 0.5), 0.3, (-0.15, 0.45))
    assert ok["success"] and ok["lifted"] and ok["xy_err"] < 0.03
    blind, _ = execute(env, sk, (0.25, 0.62), 0.0, (-0.2, 0.40), blind=True)
    assert not blind["success"]


def test_noop_is_not_success(env):
    env.reset(obj_xy=(0.05, 0.5), goal_xy=(-0.15, 0.45))
    for _ in range(10):
        env.step(env.tcp(), np.pi / 2, 0.0, observe=False)
    assert not env.success()["success"]


def test_densify_step_bound():
    steps = densify([((0.3, 0.5, 0.2), 1.0, 0.0, 0)], (0.0, 0.5, 0.2), 1.0)
    pts = np.array([s[0] for s in [((0.0, 0.5, 0.2),)] + steps])
    assert np.max(np.linalg.norm(np.diff(pts, axis=0), axis=1)) <= 0.0121


def test_helpers():
    assert len(placements(np.random.default_rng(0), 5)) == 5
    assert fps(np.random.rand(3000, 3), 64).shape == (64, 3)
    p, lo, hi = wilson(30, 30)
    assert p == 1.0 and 0.88 < lo < 0.89
