"""
Retarget the recorded human demonstration onto the UR5e, object-centrically.

The hand-centric version -- put the robot TCP where the human wrist was, at the
human wrist's orientation -- reaches only 56% of the carried segment in full
6-DoF. What fails is almost never position (1.7% out of reach); it is the wrist
ORIENTATION, which a human forearm can reach and a UR5e wrist cannot.

But the wrist orientation is not the task. The task is what happens to the box.
So this tracks the BOX pose instead and lets IK choose a wrist, with the grasp
held rigid: once the jaws close, the gripper pose is R_box(t) @ C for a constant
C fixed at grasp. That reproduces the object's motion exactly while leaving the
arm free to find its own way there.

The jaw axis is chosen here too: the jaws can span 100 mm and the box is
169 x 86 x 76 mm, so gripping across the long axis is impossible and which of
the two short axes to use is a real decision, not a detail.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import collision, ik, robot_model as rm  # noqa: E402
from scripts.analyze_demo import RUN, TCP_OFF, ang, load_demo  # noqa: E402

JAW_MAX = 0.100
EXTENT = np.array([0.1687, 0.0864, 0.0758])   # box full extents, local x/y/z
SYM = None


def grasp_frames(R_box, axis, up_axis):
    """
    Gripper rotation that grips across box axis `axis` and approaches along `up_axis`.

    Columns of the tool frame: x is jaw travel, z is approach. Both are box axes
    expressed in world, so the whole frame rides with the box.
    """
    x = R_box[:, axis]
    z = -R_box[:, up_axis]          # approach points INTO the box
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=12, help="frames between waypoints")
    ap.add_argument("--out", type=Path, default=RUN / "step2/retarget.json")
    a = ap.parse_args()

    rows, ev = load_demo()
    g, rel = ev["grasp"]["frame"], ev["release"]["frame"]
    seg = [r for r in rows if g <= r["frame"] <= rel and r["obj_R"] is not None]
    print(f"carried segment: f{g}..f{rel}, {len(seg)} samples, stride {a.stride}")

    arm = rm.load("ur5e")
    cm = collision.load(arm, "cardbox")

    # Which box axis do the jaws close across, and from which side do they come?
    # Only axes narrower than the jaw span are candidates.
    cands = [(ax, up) for ax in range(3) for up in range(3)
             if ax != up and EXTENT[ax] < JAW_MAX - 0.005]
    print(f"\njaw span {JAW_MAX*1000:.0f} mm vs box {np.round(EXTENT*1000).astype(int)} mm "
          f"-> {len(cands)} candidate grasps")

    best = None
    wps = seg[::a.stride]
    for ax, up in cands:
        qs, ok, prev = [], 0, None
        for r in wps:
            R_tool = grasp_frames(r["obj_R"], ax, up)
            tgt = pin.SE3(R_tool, r["obj_p"] - R_tool @ TCP_OFF)
            res = ik.solve_collision_free(arm, tgt, cm, n_starts=8, prefer_near=prev)
            if res.success:
                ok += 1
                prev = res.q
                qs.append((r["frame"], res.q, res.manipulability))
        frac = ok / len(wps)
        print(f"  grip across box axis {'xyz'[ax]} ({EXTENT[ax]*1000:.0f} mm), "
              f"approach along {'xyz'[up]}: {ok:2d}/{len(wps)} reachable ({100*frac:4.1f}%)")
        if best is None or frac > best[0]:
            best = (frac, ax, up, qs)

    frac, ax, up, qs = best
    print(f"\nbest: jaws across box {'xyz'[ax]} ({EXTENT[ax]*1000:.0f} mm, "
          f"{(JAW_MAX-EXTENT[ax])*1000:.0f} mm clearance), approach along {'xyz'[up]}")
    print(f"      {100*frac:.1f}% of the carried segment reachable with the grasp held rigid")
    if qs:
        m = [x[2] for x in qs]
        print(f"      manipulability over the path: min {min(m):.4f} median {np.median(m):.4f}")
        jumps = [np.rad2deg(np.abs(qs[i+1][1]-qs[i][1]).max()) for i in range(len(qs)-1)]
        print(f"      largest joint step between waypoints: {max(jumps):.1f} deg "
              f"({'one branch' if max(jumps) < 90 else 'BRANCH FLIP -- path not continuous'})")

    out = {
        "source": "runs/cardbox/step2/tracks.json",
        "segment": {"grasp": g, "release": rel, "stride": a.stride},
        "grasp_choice": {"jaw_axis": int(ax), "approach_axis": int(up),
                         "jaw_opening_needed_mm": float(EXTENT[ax] * 1000)},
        "reachable_fraction": frac,
        "waypoints": [{"frame": int(f), "q": q.tolist()} for f, q, _ in qs],
    }
    a.out.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
