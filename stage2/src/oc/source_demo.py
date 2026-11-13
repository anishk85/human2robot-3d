"""Extract an object-centric Skill from one bare-hand video (Stage-1 hand track).

What we have: camera-frame MANO joints from a near-top-down phone camera. Measured on the four
pick-place takes: in-plane (camera x/y ~ table plane) jitter is 3-5 mm/frame, but camera depth,
which is *height* here, jitters 18-36 mm/frame (p95 75-125 mm). Stage-1's closure-based grasp
detector also under-reads during the carry (fingers hidden behind the object).

So we extract only what the data supports, and say so:
  * the carry segment: inside the main sustained-closure interval, the pair of hand dwells
    (low in-plane speed) with the largest in-plane displacement between them;
  * the carry path shape in the canonical frame (x = grasp->release, y = lateral), as via-points;
  * the in-plane approach direction into the grasp, relative to the carry direction;
  * the carry speed (timing).
Heights come from object geometry (replay.Skill), not from the video. Object start := TCP at the
grasp dwell, goal := TCP at the release dwell -- used only to build the skill, never as a policy
input. Everything is in metres; the `measured` intrinsics tier of these clips (focal possibly 9%
off) scales all distances uniformly and is absorbed by retargeting to the sim scene.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "stage1" / "src"))
import refine  # noqa: E402

from .replay import Skill  # noqa: E402

CLIPS = REPO / "stage1_hand_pose_dataset_20261026" / "dataset_pose" / "clips"
TAKES = {o: f"phone_oct10__pickplace_{o}_take01" for o in ("can", "cardbox", "flask", "whitebox")}
DWELL_SPEED = 0.06       # m/s in-plane: below this the hand is "dwelling"


def load_track(clip: str):
    d = np.load(CLIPS / clip / "hand.npz")
    meta = json.loads((CLIPS / clip / "meta.json").read_text())
    fps = float(meta.get("fps", 30.0))
    J, valid, closure = d["joints_cam"], d["valid_strict"], d["closure"]
    tcp = 0.5 * (J[:, 4] + J[:, 8])                 # thumb/index tip midpoint = virtual TCP
    v, _ = refine.reject_velocity_outliers(tcp, valid, max_step_m=0.05)
    tcp, v = refine.interpolate_gaps(tcp, v, max_gap=30)
    xy = median_filter(tcp[:, :2], size=(15, 1))
    xy = uniform_filter1d(xy, 9, axis=0)
    speed = np.r_[0.0, np.linalg.norm(np.diff(xy, axis=0), axis=1)] * fps
    cl = uniform_filter1d(np.where(v, closure, 0.0), 15)
    return dict(xy=xy, speed=speed, closure=cl, valid=v, fps=fps, joints=J)


def find_carry(tr, min_disp: float = 0.05):
    """Return (s, e, info): grasp-dwell and release-dwell frame indices of the main carry."""
    g, thr = refine.grasp_from_closure(tr["closure"], tr["valid"], min_frames=15,
                                       enter_q=0.6, exit_q=0.35, bridge_frames=30)
    df = np.diff(np.r_[0, g.astype(int), 0])
    starts, ends = np.flatnonzero(df == 1), np.flatnonzero(df == -1)
    if len(starts) == 0:
        raise ValueError("no sustained-closure interval")
    xy, sp = tr["xy"], tr["speed"]
    best = None
    for a, b in zip(starts, ends):              # consider every closure interval, keep the best carry
        lo, hi = max(0, a - 10), min(len(xy), b + 10)
        dwell = np.flatnonzero(sp[lo:hi] < DWELL_SPEED) + lo
        if len(dwell) < 2:
            continue
        D = np.linalg.norm(xy[dwell][:, None] - xy[dwell][None], axis=-1)
        D[np.tril_indices(len(dwell))] = -1      # require s < e
        i, j = np.unravel_index(np.argmax(D), D.shape)
        if best is None or D[i, j] > best[2]:
            best = (int(dwell[i]), int(dwell[j]), float(D[i, j]), (int(a), int(b)))
    if best is None or best[2] < min_disp:
        raise ValueError(f"no carry >= {min_disp*100:.0f} cm found (best {0 if best is None else best[2]:.3f} m)")
    s, e, disp, interval = best
    return s, e, dict(disp_m=disp, closure_interval=interval, closure_thresholds=[float(t) for t in thr])


def extract_skill(obj: str, n_via: int = 3, approach_frames: int = 20) -> tuple[Skill, dict]:
    tr = load_track(TAKES[obj])
    s, e, info = find_carry(tr)
    xy, fps = tr["xy"], tr["fps"]
    p0, p1 = xy[s], xy[e]
    L = float(np.linalg.norm(p1 - p0))
    ex = (p1 - p0) / L
    ey = np.array([-ex[1], ex[0]])
    seg = xy[s:e + 1] - p0
    prog = np.maximum.accumulate(np.clip(seg @ ex / L, 0, 1))      # monotone progress
    lat = seg @ ey / L
    via = []
    for sv in np.linspace(0, 1, n_via + 2)[1:-1]:
        k = int(np.searchsorted(prog, sv))
        k = min(k, len(lat) - 1)
        via.append([float(sv), float(np.clip(lat[k], -0.3, 0.3)), 0.0])
    # approach: where the hand came from, relative to the carry frame, as an in-plane pre-grasp offset
    a0 = max(0, s - approach_frames)
    dv = xy[a0] - p0
    dist = float(np.linalg.norm(dv))
    app = (dv / dist) * min(dist, 0.06) if dist > 0.01 else np.zeros(2)
    approach_off = [float(app @ ex), float(app @ ey)]
    carry_speed = float(np.clip(L / max((e - s) / fps, 1e-3), 0.06, 0.15))
    skill = Skill(name=f"human_{obj}", via=via, approach_off=approach_off, carry_speed=carry_speed,
                  demo_obj_xy=(0.05, 0.50), demo_obj_yaw=0.0,
                  demo_goal_xy=tuple((np.array([0.05, 0.50]) + (p1 - p0)).tolist()))
    report = dict(obj=obj, clip=TAKES[obj], grasp_frame=s, release_frame=e,
                  carry_len_m=L, carry_s=(e - s) / fps, max_abs_lateral=float(np.abs(lat).max()),
                  approach_off=approach_off, **info)
    return skill, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objs", nargs="+", default=list(TAKES))
    ap.add_argument("--out", default=str(REPO / "stage2" / "data" / "oc" / "skills"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for o in a.objs:
        try:
            sk, rep = extract_skill(o)
        except ValueError as err:
            print(json.dumps(dict(obj=o, error=str(err))))
            continue
        (out / f"{o}.json").write_text(json.dumps(asdict(sk), indent=1))
        print(json.dumps(rep))


if __name__ == "__main__":
    main()
