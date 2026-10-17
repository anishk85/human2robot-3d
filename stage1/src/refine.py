"""Temporal clean-up between perception and geometry.

Real clips do three things that break a naive per-frame pipeline: the tracker drops the hand
for a few frames, per-frame depth at the fingertips is noisy, and the depth prior occasionally
produces an absurd metric scale. Each is handled here so the geometry stage sees a clean
series, and each is a separate function so an ablation can switch it off.
"""
from __future__ import annotations

import numpy as np

SCALE_LIMITS = (0.4, 2.5)      # a clip needing more correction than this is not trustworthy


def interpolate_gaps(values: np.ndarray, valid: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Linearly fill gaps of at most `max_gap` frames. Longer gaps stay invalid.

    Short dropouts are tracker hiccups and interpolating them recovers usable frames; long
    dropouts mean the hand genuinely left the scene, and inventing motion there would put
    fictional demonstrations into the training set.
    """
    out = values.copy()
    filled = valid.copy()
    n = len(valid)
    i = 0
    while i < n:
        if valid[i]:
            i += 1
            continue
        j = i
        while j < n and not valid[j]:
            j += 1
        if i > 0 and j < n and (j - i) <= max_gap:      # interior gap, short enough
            a, b = out[i - 1], out[j]
            for k in range(i, j):
                w = (k - i + 1) / (j - i + 1)
                out[k] = a * (1 - w) + b * w
            filled[i:j] = True
        i = j
    return out, filled


def temporal_median(series: np.ndarray, valid: np.ndarray, window: int = 5) -> np.ndarray:
    """Median filter along time over valid frames only: removes single-frame depth spikes."""
    out = series.copy()
    n = len(series)
    half = window // 2
    for t in range(n):
        if not valid[t]:
            continue
        lo, hi = max(0, t - half), min(n, t + half + 1)
        sel = valid[lo:hi]
        if sel.sum() >= 3:
            out[t] = np.median(series[lo:hi][sel], axis=0)
    return out


def clamp_scale(scale: float) -> tuple[float, bool]:
    """Keep the clip's depth scale inside a plausible band.

    A factor far from 1 means the span prior and the depth prior disagree badly, which on
    monocular video usually means the intrinsics are wrong rather than the depth. Applying it
    anyway pushes the whole scene metres away and the ROI crop then finds nothing, so we clamp
    and flag the clip instead of silently producing broken geometry.
    """
    lo, hi = SCALE_LIMITS
    if lo <= scale <= hi:
        return scale, True
    return float(np.clip(scale, lo, hi)), False


def adaptive_radius(cloud_tcp_norms: np.ndarray, base: float, min_points: int = 200,
                    max_growth: float = 3.0) -> float:
    """Grow the ROI until it holds enough points, up to a limit.

    A fixed radius assumes we know the scale. When the hand hovers above a surface, or the
    scale is off, a 15 cm ball can be empty; growing it keeps the observation populated
    instead of handing the policy a cloud of zeros.
    """
    if len(cloud_tcp_norms) == 0:
        return base
    for mult in (1.0, 1.5, 2.0, max_growth):
        if (cloud_tcp_norms <= base * mult).sum() >= min_points:
            return base * mult
    return base * max_growth


def reject_velocity_outliers(pos: np.ndarray, valid: np.ndarray, max_step_m: float,
                             robust_k: float = 6.0, hard_ceiling_m: float = 0.25,
                             ) -> tuple[np.ndarray, int]:
    """Invalidate frames whose implied hand speed is physically impossible.

    On real clips the tracker occasionally locks onto a different hand, or onto an arm, and the
    TCP teleports. Those frames arrive in contiguous blocks rather than as isolated spikes, so
    a smoothing filter cannot remove them — it just spreads the error. Marking them invalid and
    letting gap interpolation bridge short blocks is the honest treatment: a demonstration is
    better shortened than silently corrupted.
    """
    out = valid.copy()
    idx = np.flatnonzero(valid)
    dropped = 0

    # A fixed metric limit does not survive contact with a monocular scale estimate. Positions
    # are scaled by a per-clip factor, so on a clip scaled by 1.5 a perfectly ordinary 1 m/s
    # reach reads as 1.5 m/s and gets rejected; that cost a third of the frames on one clip.
    # Derive the limit from the clip's own step distribution instead, keeping a hard ceiling for
    # genuine teleports, which are the thing this filter exists to catch.
    if len(idx) > 4:
        steps = np.array([np.linalg.norm(pos[b] - pos[a]) / (b - a)
                          for a, b in zip(idx[:-1], idx[1:])])
        med = float(np.median(steps))
        mad = float(np.median(np.abs(steps - med))) or 1e-6
        limit = min(max(max_step_m, med + robust_k * mad), hard_ceiling_m)
    else:
        limit = max_step_m
    max_step_m = limit

    anchor = None
    for b in idx:
        if anchor is None:
            anchor = b
            continue
        # compare against the last frame we actually accepted, otherwise one rejected frame
        # hides the very jump it was rejected for from the following comparison
        if np.linalg.norm(pos[b] - pos[anchor]) > max_step_m * (b - anchor):
            out[b] = False
            dropped += 1
        else:
            anchor = b
    return out, dropped


def drop_short_runs(valid: np.ndarray, min_run: int) -> tuple[np.ndarray, int]:
    """Discard isolated valid frames.

    A single tracked frame surrounded by dropouts cannot be part of a demonstration: there is
    no velocity to estimate and no context, and in practice these are momentary detections on
    clutter. They also dominate the jump statistics, since the step to the next real frame is
    measured across a long gap.
    """
    out = valid.copy()
    n, i, dropped = len(valid), 0, 0
    while i < n:
        if not valid[i]:
            i += 1
            continue
        j = i
        while j < n and valid[j]:
            j += 1
        if j - i < min_run:
            out[i:j] = False
            dropped += j - i
        i = j
    return out, dropped


def grasp_from_closure(closure: np.ndarray, valid: np.ndarray, min_frames: int,
                       enter_q: float = 0.75, exit_q: float = 0.55,
                       min_span: float = 0.12, bridge_frames: int = 15,
                       constant_contact_level: float = 0.6,
                       ) -> tuple[np.ndarray, tuple[float, float]]:
    """Detect grasps as sustained closure, with thresholds taken from the clip itself.

    A fixed threshold does not transfer: the closure signal's absolute level depends on hand
    size in frame and on the landmark model, and on real footage a firm grasp peaked at 0.40
    where an 0.45 cut-off saw nothing at all. What *is* reliable is the shape — closure rises
    into the grasp and falls at release — so we place the thresholds inside the clip's own
    range and use hysteresis, entering a grasp at the higher level and only leaving below the
    lower one, which stops a wobbling signal from chopping one grasp into several.

    `min_span` guards the degenerate case: if closure barely varies, the hand never grasped and
    quantiles of noise would otherwise invent an interval.
    """
    c = closure[valid]
    if c.size < min_frames:
        return np.zeros(len(closure), bool), (np.nan, np.nan)
    lo, hi = float(np.quantile(c, 0.10)), float(np.quantile(c, 0.95))
    if hi - lo < min_span:
        # The clip shows only one grasp state, so there is no contrast to threshold. This
        # happens when the detector only fires during contact and never sees the open approach.
        # Decide from the level instead: a segment sitting high the whole time is one long
        # grasp, and a segment sitting low never grasped. Returning "no grasp" for both, as a
        # pure contrast test does, silently throws away entire demonstrations.
        if float(np.median(c)) >= constant_contact_level:
            flag = np.zeros(len(closure), bool)
            flag[valid] = True
            return flag, (lo, hi)
        return np.zeros(len(closure), bool), (lo, hi)
    enter = lo + enter_q * (hi - lo)
    exit_ = lo + exit_q * (hi - lo)

    flag = np.zeros(len(closure), bool)
    on = False
    for t in range(len(closure)):
        if not valid[t]:
            continue
        if not on and closure[t] >= enter:
            on = True
        elif on and closure[t] < exit_:
            on = False
        flag[t] = on

    # bridge brief releases: while an object is being carried the fingers are often hidden
    # behind it, so the curl cue underreads for a few frames. A grasp cannot physically be
    # released and re-established within half a second mid-transport, so a short gap between
    # two detected grasps is one grasp.
    i = 0
    while i < len(flag):
        if not flag[i]:
            j = i
            while j < len(flag) and not flag[j]:
                j += 1
            if 0 < i and j < len(flag) and (j - i) <= bridge_frames:
                flag[i:j] = True
            i = j
        else:
            i += 1

    # enforce a minimum duration so a brief flicker is not reported as a grasp
    i = 0
    while i < len(flag):
        if flag[i]:
            j = i
            while j < len(flag) and flag[j]:
                j += 1
            if j - i < min_frames:
                flag[i:j] = False
            i = j
        else:
            i += 1
    return flag, (enter, exit_)


# MediaPipe hand topology as a kinematic tree rooted at the wrist
HAND_TREE = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10),
             (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18),
             (18, 19), (19, 20)]


def canonical_bone_lengths(xyz: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """One bone length per edge for the whole clip, taken as the per-frame median.

    A hand is a near-rigid linkage, so every frame should agree on these. They do not, which is
    what the bone-length CV measures; taking the median gives the skeleton the clip is most
    consistent with.
    """
    lens = np.full(len(HAND_TREE), np.nan, np.float32)
    P = xyz[valid]
    if len(P) == 0:
        return lens
    for k, (a, b) in enumerate(HAND_TREE):
        dd = np.linalg.norm(P[:, b] - P[:, a], axis=1)
        dd = dd[np.isfinite(dd) & (dd > 1e-6)]
        if dd.size:
            lens[k] = np.median(dd)
    return lens


def project_to_skeleton(xyz: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Rescale each bone to its canonical length, keeping the estimated bone *directions*.

    Walking outward from the wrist, every joint is replaced by its parent plus the unit
    direction the detector proposed, times the length the clip agrees on. Directions carry the
    articulation information we actually want; magnitudes are where a monocular detector guesses
    worst, because a foreshortened finger and a short finger look the same. This enforces a
    constant skeleton without discarding pose.
    """
    out = xyz.copy()
    for k, (a, b) in enumerate(HAND_TREE):
        if not np.isfinite(lengths[k]):
            continue
        # direction must come from the ORIGINAL pose: once a parent has been moved, the vector
        # from the new parent to the old child is no longer the direction the detector proposed,
        # and using it would rotate the finger as well as rescale it
        d = xyz[b] - xyz[a]
        n = np.linalg.norm(d)
        if n < 1e-9:
            continue
        out[b] = out[a] + d / n * lengths[k]
    return out


def enforce_skeleton(xyz: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Apply `project_to_skeleton` to every valid frame of a sequence."""
    lengths = canonical_bone_lengths(xyz, valid)
    out = xyz.copy()
    for t in np.flatnonzero(valid):
        if np.isfinite(xyz[t]).all():
            out[t] = project_to_skeleton(xyz[t], lengths)
    return out


PALM_IDS = [0, 5, 9, 13, 17]            # wrist plus the four finger roots
FINGER_ROOTS = {5: [5, 6, 7, 8], 9: [9, 10, 11, 12], 13: [13, 14, 15, 16], 17: [17, 18, 19, 20],
                1: [1, 2, 3, 4]}        # thumb chain hangs off the wrist


def _kabsch(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and translation taking `src` onto `dst` in a least-squares sense."""
    cs, cd = src.mean(0), dst.mean(0)
    H = (src - cs).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cd - R @ cs


def enforce_skeleton_rigid(xyz: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Impose a single consistent hand skeleton: rigid palm, fixed-length finger bones.

    The earlier version constrained only wrist-to-knuckle distances, which left the knuckles
    free to slide relative to each other; measured bone-length variation actually went *up*,
    because the palm was deforming to absorb the error. A palm is rigid, so the right
    constraint is to fit one canonical palm into each frame by rotation and translation, then
    hang the finger chains off the fitted knuckles using the bone directions the detector
    proposed and the lengths the clip agrees on.
    """
    out = xyz.copy()
    idx = np.flatnonzero(valid & np.isfinite(xyz).all(axis=(1, 2)))
    if len(idx) < 3:
        return out
    lengths = canonical_bone_lengths(xyz, valid)
    length_of = {(a, b): lengths[k] for k, (a, b) in enumerate(HAND_TREE)}

    # canonical palm: the frame whose inter-palm distances are closest to the clip median
    palms = xyz[idx][:, PALM_IDS]
    pair = [(i, j) for i in range(len(PALM_IDS)) for j in range(i + 1, len(PALM_IDS))]
    D = np.stack([[np.linalg.norm(p[i] - p[j]) for i, j in pair] for p in palms])
    ref = palms[int(np.argmin(np.abs(D - np.median(D, 0)).sum(1)))]

    for t in idx:
        R, tr = _kabsch(ref, xyz[t][PALM_IDS])
        fitted = (ref @ R.T) + tr
        for k, j in enumerate(PALM_IDS):
            out[t, j] = fitted[k]
        for root, chain in FINGER_ROOTS.items():
            if root == 1:                                  # thumb: first bone from the wrist
                d = xyz[t, 1] - xyz[t, 0]
                n = np.linalg.norm(d)
                L = length_of.get((0, 1), np.nan)
                out[t, 1] = out[t, 0] + (d / n * L if n > 1e-9 and np.isfinite(L) else d)
            for a, b in zip(chain[:-1], chain[1:]):
                d = xyz[t, b] - xyz[t, a]
                n = np.linalg.norm(d)
                L = length_of.get((a, b), np.nan)
                out[t, b] = out[t, a] + (d / n * L if n > 1e-9 and np.isfinite(L) else d)
    return out


def reject_lateral_outliers(uv: np.ndarray, valid: np.ndarray, max_palm_per_frame: float = 1.2,
                            ) -> tuple[np.ndarray, int]:
    """Reject frames by *image-plane* hand motion, measured in palm widths per frame.

    Rejecting on 3D speed conflates two different things. Inspecting the frames a metric limit
    discarded, some showed 70 px of genuine landmark motion (a fast reach, which we want to
    keep) while others showed 6-11 px with a large 3D step, which is depth noise alone. The
    image plane carries the honest motion signal: it has no dependence on the monocular scale
    estimate or on per-landmark depth. Normalising by palm width makes the limit independent of
    how large the hand appears, so one threshold works across clips.

    Depth noise is then a filtering problem, handled by the temporal median on z, rather than a
    reason to throw a frame away.
    """
    out = valid.copy()
    idx = np.flatnonzero(valid)
    dropped = 0
    anchor = None
    for b in idx:
        if anchor is None:
            anchor = b
            continue
        palm = np.linalg.norm(uv[b, 5] - uv[b, 17])
        if palm < 1e-6:
            continue
        motion = np.linalg.norm(uv[b].mean(0) - uv[anchor].mean(0)) / palm / (b - anchor)
        if motion > max_palm_per_frame:
            out[b] = False
            dropped += 1
        else:
            anchor = b
    return out, dropped
