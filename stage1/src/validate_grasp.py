"""Does our grasp detector fire when the object actually moves?

Grasp timing has been inferred all along from the hand alone: aperture from the thumb-index
distance over palm width, closure from pinch or finger curl. It has never been checked against
anything external, because neither the internet clips nor HO-Cap gave us an independent signal on
our own footage.

The object tags give one. A tag stuck to the object yields its pose per frame, so the object's
speed is measurable without reference to the hand. If the grasp flag is meaningful, the object
should be stationary while the flag is off and moving while it is on, and the two should switch
within a few frames of each other.

This measures that agreement three ways: how well aperture separates moving from stationary frames,
how far apart the two transitions are in time, and what the detector's error rate looks like at the
threshold the pipeline actually uses. It is a validation of stage 1 against physics rather than
against another model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SCENE_IDS, OBJ_IDS = {"0", "1"}, {"10", "11", "12", "13", "14", "15"}


def obj_speed(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Object speed in mm/s from the tag's translation, and the times it is defined at."""
    ts, ps = [], []
    for r in rows:
        tags = r.get("tags") or {}
        hit = [v for k, v in tags.items() if k in OBJ_IDS]
        if hit:
            ts.append(r["t"])
            ps.append(hit[0]["t"])
    if len(ts) < 3:
        return np.array([]), np.array([])
    ts, ps = np.array(ts), np.array(ps)
    dt = np.diff(ts)
    ok = dt > 1e-6
    v = np.full(len(ts) - 1, np.nan)
    v[ok] = np.linalg.norm(np.diff(ps, axis=0)[ok], axis=1) / dt[ok] * 1000.0
    return ts[1:], v


def main(folder: str, move_thresh: float, ap_thresh: float) -> None:
    takes = sorted(Path(folder).glob("*_baseline/frames.json"))
    print(f"{len(takes)} takes with baseline output\n")
    print(f"object counted as moving above {move_thresh:.0f} mm/s; "
          f"grasp called above closure {ap_thresh:.2f}\n")
    print(f"{'take':28} {'n':>4} {'moving':>7} {'AUC':>6} {'agree':>7} {'lag':>7}")
    print("-" * 66)
    out = {}
    for tp in takes:
        rows = json.loads(tp.read_text())
        ts, v = obj_speed(rows)
        if len(ts) < 5:
            print(f"{tp.parent.name[:-9]:28} {len(rows):4d}   (object tag too sparse)")
            continue
        # Closure, not raw aperture. Aperture is a pinch measure: wrapping a hand round a 7 cm
        # box keeps thumb and index far apart, so it reads "open" through a firm grasp. The
        # pipeline's own grasp signal is max(pinch, finger curl) for exactly that reason, and
        # validating against aperture alone tests a signal the pipeline does not use.
        from tcp import closure_signal
        ap_t = np.array([r["t"] for r in rows if r.get("hand")])
        ap_v = np.array([closure_signal(np.asarray(r["joints"], np.float32))
                         for r in rows if r.get("hand")])
        if len(ap_t) < 5:
            print(f"{tp.parent.name[:-9]:28} {len(rows):4d}   (too few hand frames)")
            continue
        ap = np.interp(ts, ap_t, ap_v)
        good = np.isfinite(v)
        ts, v, ap = ts[good], v[good], ap[good]
        if len(ts) < 5 or not (0 < (v > move_thresh).sum() < len(v)):
            print(f"{tp.parent.name[:-9]:28} {len(ts):4d}   "
                  f"(object never moves, or never stops)")
            continue

        moving = v > move_thresh
        # Separability without choosing a threshold: the probability that a randomly chosen moving
        # frame has a lower aperture than a randomly chosen stationary one. 0.5 is chance.
        a_m, a_s = ap[moving], ap[~moving]
        # closure is high when grasping, so a moving object should carry the HIGHER value
        auc = float(np.mean((a_m[:, None] > a_s[None, :]).astype(float)
                            + 0.5 * (a_m[:, None] == a_s[None, :])))
        grasp = ap > ap_thresh
        agree = float(np.mean(grasp == moving))
        # how far apart the first transitions are
        def first(x):
            idx = np.flatnonzero(x)
            return ts[idx[0]] if len(idx) else np.nan
        lag = first(moving) - first(grasp)
        print(f"{tp.parent.name[:-9]:28} {len(ts):4d} {100*moving.mean():6.0f}% "
              f"{auc:6.2f} {100*agree:6.0f}% {lag:+6.2f}s")
        out[tp.parent.name[:-9]] = dict(n=len(ts), moving_frac=float(moving.mean()),
                                        auc=auc, agree=agree, lag=float(lag),
                                        closure_moving=float(a_m.mean()),
                                        closure_still=float(a_s.mean()))
    if out:
        Path(folder, "grasp_validation.json").write_text(json.dumps(out, indent=2))
        print(f"\nwrote {folder}/grasp_validation.json")
        aucs = [v["auc"] for v in out.values()]
        print(f"\nAUC across takes: mean {np.mean(aucs):.2f}  "
              f"(0.5 is chance, 1.0 is perfect separation)")
        print("AUC asks whether a lower aperture really does coincide with the object moving,")
        print("without committing to a threshold. Agreement and lag then say how well the")
        print("threshold the pipeline actually uses lines up in time.")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("folder", nargs="?", default="../../Dataset")
    a.add_argument("--move-thresh", type=float, default=20.0, help="mm/s")
    a.add_argument("--ap-thresh", type=float, default=0.5,
                   help="closure above this counts as a grasp")
    args = a.parse_args()
    main(args.folder, args.move_thresh, args.ap_thresh)
