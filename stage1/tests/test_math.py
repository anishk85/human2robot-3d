"""Backend-free checks on the geometry and grasp logic. Run: python3 tests/test_math.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import scene as sc          # noqa: E402
import tcp as t             # noqa: E402


def synthetic_hand(open_m: float = 0.08) -> np.ndarray:
    """A crude but anatomically ordered right hand, palm facing -z, in metres."""
    p = np.zeros((21, 3), np.float32)
    p[0] = [0, 0, 0]                                     # wrist
    p[5], p[9], p[13], p[17] = [0.03, 0.09, 0], [0.01, 0.10, 0], [-0.01, 0.095, 0], [-0.03, 0.085, 0]
    p[4] = [0.055, 0.06, 0]                              # thumb tip
    p[8] = [0.055 - open_m, 0.06, 0]                     # index tip, `open_m` away from thumb
    p[12] = [0.01, 0.185, 0]                             # middle tip, sets the hand span
    return p


def main() -> None:
    p = synthetic_hand()

    R = t.orthonormal_frame(p)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-5), "frame not orthonormal"
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-5), "frame not right-handed"
    assert np.allclose(t.six_d_to_rot(t.rot_to_6d(R)), R, atol=1e-5), "6D rotation roundtrip"

    pos, R2, ap = t.tcp_from_hand(p, 0.015, 0.095)
    assert np.allclose(pos, 0.5 * (p[4] + p[8]), atol=1e-6), "TCP is not the thumb-index midpoint"
    assert 0.7 < ap <= 1.0, f"open hand should read near 1, got {ap}"
    assert t.tcp_from_hand(synthetic_hand(0.016), 0.015, 0.095)[2] < 0.1, "closed pinch should read near 0"
    assert abs(t.hand_span(p) - 0.185) < 1e-3, "hand span"

    # closing the pinch must not swing the orientation frame (the pinch-degeneracy test)
    ang = np.degrees(np.arccos(np.clip(np.trace(R.T @ t.orthonormal_frame(synthetic_hand(0.016))) / 2 - 0.5, -1, 1)))
    assert ang < 1.0, f"frame rotated {ang:.1f} deg when the pinch closed; MCP basis is broken"

    ap_series = np.array([1, 1, .9, .2, .1, .1, .1, .9, 1, .2, 1], np.float32)
    g = t.contact_intervals(ap_series, 0.35, 4)
    assert g.tolist() == [False] * 3 + [True] * 4 + [False] * 4, f"contact intervals wrong: {g.tolist()}"

    rng = np.random.default_rng(0)
    pts = rng.normal(0, 0.1, (5000, 3)).astype(np.float32)
    s = sc.fps_sample(pts, 1024)
    assert s.shape == (1024, 3), s.shape
    assert sc.fps_sample(pts[:10], 1024).shape == (1024, 3), "sparse crop must pad to fixed size"
    assert (np.linalg.norm(sc.crop_sphere(pts, 0.15), axis=1) <= 0.15 + 1e-6).all(), "crop"

    tf = sc.to_tcp_frame(np.array([[1.0, 0, 0]], np.float32), np.zeros(3, np.float32), R)
    assert np.allclose(tf[0], R.T @ np.array([1.0, 0, 0]), atol=1e-6), "TCP-frame transform"

    latch = sc.ContactLatch()
    live = rng.normal(0, 0.05, (800, 3)).astype(np.float32)
    assert len(latch.update(live, False)) == 800, "no latch while open"
    first = latch.update(live, True)
    assert len(first) == 800 + 256, "latch must append captured object points"
    thin = live[:50]
    assert len(latch.update(thin, True)) == 50 + 256, "latch must survive an occluded frame"
    assert len(latch.update(live, False)) == 800, "latch must drop on release"

    print("all math checks passed")


if __name__ == "__main__":
    main()
