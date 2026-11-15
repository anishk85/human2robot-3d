"""Tests for skill extraction from the hand tracks and the DP3 policy plumbing."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oc.policy import DP3, load_demos, shift_aug, yaw_feat  # noqa: E402
from oc.source_demo import TAKES, extract_skill  # noqa: E402


def test_skills_extract_for_all_takes():
    for obj in TAKES:
        sk, rep = extract_skill(obj)
        assert 0.05 < rep["carry_len_m"] < 0.6, rep
        assert rep["grasp_frame"] < rep["release_frame"]
        assert all(abs(v[1]) <= 0.3 for v in sk.via)
        assert 0.06 <= sk.carry_speed <= 0.15


def test_policy_shapes_and_normaliser_roundtrip():
    lo, hi = -np.ones(6), np.ones(6)
    pol = DP3(n_obs=2, horizon=16, act_lo=lo, act_hi=hi, state_lo=lo, state_hi=hi)
    clouds = torch.randn(3, 2, 128, 3)
    acts = torch.rand(3, 16, 6) * 2 - 1
    assert pol.loss(clouds, acts).ndim == 0
    out = pol.act(clouds, steps=4)
    assert out.shape == (3, 16, 6)
    x = torch.rand(5, 6)
    assert torch.allclose(pol.act_norm.denorm(pol.act_norm.norm(x)), x, atol=1e-5)


def test_policy_uses_cloud():
    """Different clouds must give different conditioning (guards against a dead encoder)."""
    lo, hi = -np.ones(6), np.ones(6)
    pol = DP3(act_lo=lo, act_hi=hi, state_lo=lo, state_hi=hi)
    a = pol.cond(torch.randn(1, 2, 256, 3))
    b = pol.cond(torch.randn(1, 2, 256, 3) + 0.3)
    assert (a - b).abs().max() > 1e-3


def test_shift_aug_is_rigid_in_plane_translation():
    """One offset per sample, shared by all frames and points; z untouched; within bounds."""
    torch.manual_seed(0)
    c = torch.randn(64, 2, 32, 3)
    d = shift_aug(c, (0.15, 0.10)) - c
    assert torch.allclose(d, d[:, :1, :1].expand_as(d), atol=1e-6)   # rigid: same offset everywhere in a sample
    assert d[..., 2].abs().max() == 0
    assert d[..., 0].abs().max() <= 0.15 and d[..., 1].abs().max() <= 0.10
    assert d[:, 0, 0, 0].std() > 0.03                        # offsets actually vary across samples


def test_yaw_feat_is_pi_symmetric():
    assert np.allclose(yaw_feat(np.array(0.3)), yaw_feat(np.array(0.3 + np.pi)))


def test_load_demos_chunks_relative_to_current_tcp(tmp_path):
    T = 10
    tcp = np.cumsum(np.full((T, 3), 0.01, np.float32), 0)
    np.savez(tmp_path / "d.npz", cloud=np.zeros((T, 8, 3), np.float16), tcp=tcp,
             jaw_yaw=np.zeros(T, np.float32), jaw=np.zeros(T, np.float32), act_tcp=tcp + 0.01,
             act_yaw=np.zeros(T, np.float32), act_close=np.zeros(T, np.float32), ep_ends=np.array([T]))
    D = load_demos([tmp_path / "d.npz"], n_obs=2, horizon=4)
    assert D["act"].shape == (T, 4, 6)
    assert np.allclose(D["act"][0, 0, :3], 0.01)            # first target is 1 cm ahead of tcp[0]
    assert np.allclose(D["act"][-1, -1, :3], 0.01)          # padded with the last action at episode end
    assert (D["idx"][0] == [0, 0]).all() and (D["idx"][5] == [4, 5]).all()
