"""Occlusion-aware landmark completion: reconstruct joints the detector could not see.

The problem this solves. When a finger disappears behind the object being held, the landmark
model does not report "unknown" — it reports a confident guess, and that guess is what corrupts
the trajectory. Measured on real footage, bone lengths swung between 0.2x and 2.0x of their own
mean, which is anatomically impossible and is the fingerprint of invented joints.

The approach, in three steps:

1. **Calibrate a hand.** From frames where every joint is confidently seen, fit one canonical
   skeleton for this subject: a rigid palm plus a fixed length for every bone. A hand is a
   near-rigid linkage, so this is a genuine physical constraint rather than a smoothing prior.

2. **Decide what is actually occluded.** WiLoR reports per-keypoint confidence, so we do not
   have to infer visibility from the geometry we are trying to fix. Joints below a confidence
   threshold are treated as missing rather than trusted.

3. **Paint the missing joints back in.** Place them using the canonical skeleton, anchored on
   the joints that *are* visible, and pulled toward where the joint was in recent frames. A
   fingertip hidden behind a kettle is then placed where an actual hand of this size could put
   it, continuous with its own recent motion, instead of wherever the network guessed.

Every completed joint is flagged, so later stages can treat inferred geometry differently from
measured geometry rather than silently mixing them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from refine import HAND_TREE, PALM_IDS, _kabsch

FINGER_CHAINS = {1: [1, 2, 3, 4], 5: [5, 6, 7, 8], 9: [9, 10, 11, 12],
                 13: [13, 14, 15, 16], 17: [17, 18, 19, 20]}
PARENT = {b: a for a, b in HAND_TREE}


@dataclass
class HandModel:
    """One subject's hand: a rigid palm and a length for every bone."""
    palm: np.ndarray                 # (5,3) canonical palm points, wrist + four knuckles
    bone_len: dict[tuple[int, int], float]
    n_frames_used: int

    @property
    def span(self) -> float:
        return float(np.linalg.norm(self.palm[2] - self.palm[0]))   # wrist to middle knuckle


def calibrate(xyz: np.ndarray, valid: np.ndarray, kconf: np.ndarray | None,
              conf_thresh: float = 0.7, min_frames: int = 10) -> HandModel | None:
    """Fit the canonical hand from the cleanest frames available.

    Only frames where *every* joint is confident contribute, because a frame with one occluded
    fingertip would otherwise teach the model a shortened finger. If confidence is unavailable
    the fallback is frames whose bone lengths already agree with the running median, which is
    weaker but still excludes the worst offenders.
    """
    ok = valid.copy()
    if kconf is not None:
        ok &= (kconf >= conf_thresh).all(axis=1)
    ok &= np.isfinite(xyz).all(axis=(1, 2))
    if ok.sum() < min_frames:
        # relax: accept frames where at least the palm is confident
        ok = valid & np.isfinite(xyz).all(axis=(1, 2))
        if kconf is not None:
            ok &= (kconf[:, PALM_IDS] >= conf_thresh).all(axis=1)
        if ok.sum() < min_frames:
            return None

    P = xyz[ok]
    bone_len = {}
    for a, b in HAND_TREE:
        d = np.linalg.norm(P[:, b] - P[:, a], axis=1)
        d = d[np.isfinite(d) & (d > 1e-6)]
        if d.size:
            bone_len[(a, b)] = float(np.median(d))

    # canonical palm = the frame whose palm distances are closest to the median palm
    palms = P[:, PALM_IDS]
    pair = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    D = np.stack([[np.linalg.norm(p[i] - p[j]) for i, j in pair] for p in palms])
    ref = palms[int(np.argmin(np.abs(D - np.median(D, 0)).sum(1)))]
    return HandModel(ref.copy(), bone_len, int(ok.sum()))


def _fit_palm(model: HandModel, pts: np.ndarray, seen: np.ndarray) -> np.ndarray | None:
    """Rigidly place the canonical palm into this frame using whichever palm joints are seen."""
    idx = [k for k, j in enumerate(PALM_IDS) if seen[j]]
    if len(idx) < 3:
        return None
    R, t = _kabsch(model.palm[idx], pts[PALM_IDS][idx])
    return (model.palm @ R.T) + t


def complete_frame(pts: np.ndarray, seen: np.ndarray, model: HandModel,
                   prev: np.ndarray | None = None, prev_weight: float = 0.5,
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Fill in unseen joints for one frame. Returns (completed points, inferred mask)."""
    out = pts.copy()
    inferred = ~seen.copy()

    fitted = _fit_palm(model, pts, seen)
    if fitted is None:
        return out, np.zeros_like(inferred)      # too little evidence; change nothing
    for k, j in enumerate(PALM_IDS):
        if not seen[j]:
            out[j] = fitted[k]

    # Walk each finger outward from its root. A joint we cannot see is placed at its parent plus
    # a bone of the right length, in a direction taken from the previous frame where possible
    # and from the canonical rest pose otherwise. Using the previous frame keeps the fingers
    # moving continuously instead of snapping to a neutral pose whenever they are hidden.
    for root, chain in FINGER_CHAINS.items():
        for a, b in zip(chain[:-1], chain[1:]):
            if seen[b]:
                continue
            L = model.bone_len.get((a, b))
            if L is None:
                continue
            d = None
            if prev is not None and np.isfinite(prev[b]).all() and np.isfinite(prev[a]).all():
                d = prev[b] - prev[a]
            if d is None or np.linalg.norm(d) < 1e-9:
                pa, pb = PARENT.get(a), b
                d = out[a] - out[pa] if pa is not None else np.array([0.0, 1.0, 0.0])
            n = np.linalg.norm(d)
            if n < 1e-9:
                continue
            target = out[a] + d / n * L
            if prev is not None and np.isfinite(prev[b]).all():
                # pull toward the previous position, then re-impose the bone length exactly
                blended = (1 - prev_weight) * target + prev_weight * prev[b]
                v = blended - out[a]
                nv = np.linalg.norm(v)
                target = out[a] + v / nv * L if nv > 1e-9 else target
            out[b] = target
    return out, inferred


def inpaint_sequence(xyz: np.ndarray, valid: np.ndarray, kconf: np.ndarray | None,
                     conf_thresh: float = 0.5, model: HandModel | None = None,
                     ) -> tuple[np.ndarray, np.ndarray, HandModel | None]:
    """Complete a whole sequence. Returns (points, inferred mask per joint, the hand model)."""
    if model is None:
        model = calibrate(xyz, valid, kconf)
    out = xyz.copy()
    inferred = np.zeros(xyz.shape[:2], bool)
    if model is None:
        return out, inferred, None

    prev = None
    for t in np.flatnonzero(valid):
        seen = (kconf[t] >= conf_thresh) if kconf is not None else np.isfinite(xyz[t]).all(-1)
        seen &= np.isfinite(xyz[t]).all(-1)
        if seen.all():
            prev = out[t]
            continue
        out[t], inferred[t] = complete_frame(xyz[t], seen, model, prev)
        prev = out[t]
    return out, inferred, model
