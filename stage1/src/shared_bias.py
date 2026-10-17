"""Is the tracker's error a reproducible bias, or is it noise?

The self-correcting loop rests on one assumption: run the same tracker on the human video and on
the robot's attempt, and the tracker's mistakes are the same in both, so subtracting one trajectory
from the other cancels them. That is a strong claim about the error, and it is testable without a
robot. If the error is a deterministic function of the state, then two frames showing the hand in
the same pose must carry the same error, and differencing removes it. If the error is noise, then
differencing two independent draws gives something sqrt(2) times *worse* than either, and the loop
amplifies the very thing it was meant to remove.

So: run the pipeline over several sequences, find pairs of frames from *different* sequences where
the ground-truth pose is nearly identical, and compare the errors at the two frames.

    shared fraction = 1 - E[|e_A - e_B|^2] / (E[|e_A|^2] + E[|e_B|^2])

which is 1 when the two errors are identical (pure shared bias, differencing is exact), 0 when they
are independent with equal variance (pure noise, differencing gains nothing and costs sqrt(2)), and
negative when they are anticorrelated. The matching tolerance is swept, because a bias field is
only shared to the extent that the two states really are the same state.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np
import yaml

import hand_backends as hb
import tcp_frames as tf
from crop_correction import apply as crop_apply
from multiview import ROOT
from pnp_pose import place, solve_hand_pose

def cache_path(side: str) -> Path:
    return Path(f"../data/out/shared_bias_{side}.pkl")


def K_of(serial: str) -> np.ndarray:
    c = yaml.safe_load(open(ROOT / "calibration" / "intrinsics" / f"{serial}.yaml"))["color"]
    return np.array([[c["fx"], 0, c["ppx"]], [0, c["fy"], c["ppy"]], [0, 0, 1]], float)


def ang(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def collect(cam: str, side: str, per_seq: int, stride: int) -> list[dict]:
    """Pose, prediction and error for every usable frame, across every sequence."""
    from wilor_full import WiLoRFull

    K = K_of(cam)
    want = 0 if side == "right" else 1
    det = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer=side)
    wf = WiLoRFull()

    rows = []
    for seq in sorted(p.name for p in (ROOT / "subject_1").iterdir() if p.is_dir()):
        d = ROOT / "subject_1" / seq / cam
        if not d.exists():
            continue
        got = 0
        for lp in sorted(d.glob("label_*.npz"))[::stride]:
            if got >= per_seq:
                break
            idx = lp.stem.split("_")[1]
            ip = d / f"color_{idx}.jpg"
            if not ip.exists():
                continue
            gt = np.load(lp, allow_pickle=True)["hand_joints_3d"][want].astype(float)
            if not np.isfinite(gt).all() or np.allclose(gt, -1):
                continue
            img = cv2.imread(str(ip))
            hf = det(img)
            if not hf.ok:
                continue
            r = wf(img, is_right=(side == "right"))
            if r is None:
                continue
            J = crop_apply(r["joints_rel"].astype(float), hf.uv.mean(0), K)
            sol = solve_hand_pose(J, hf.uv, K.astype(np.float32), None)
            if sol is None:
                continue
            P = place(J, *sol[:2])
            R_gt, R_pr = tf.frame_three_point(gt), tf.frame_three_point(P)
            rows.append(dict(
                seq=seq, frame=idx,
                R_gt=R_gt, t_gt=gt.mean(0),
                # the error expressed in the ground-truth body frame, which is what a bias field
                # would be constant in: a tracker that always under-rotates the wrist does so
                # relative to the hand, not relative to the world
                E=R_gt.T @ R_pr,
                e_t=R_gt.T @ (P.mean(0) - gt.mean(0)),
            ))
            got += 1
        print(f"  {seq}: {got} frames")
    return rows


def analyse(rows: list[dict], rot_tol: float, pos_tol: float) -> dict | None:
    """Pair up frames from different sequences that show the hand in the same pose."""
    pairs = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            if a["seq"] == b["seq"]:
                continue                       # same clip would share temporal luck, not bias
            if ang(a["R_gt"].T @ b["R_gt"]) > rot_tol:
                continue
            if np.linalg.norm(a["t_gt"] - b["t_gt"]) > pos_tol:
                continue
            pairs.append((a, b))
    if len(pairs) < 10:
        return None

    ra = np.array([ang(a["E"]) for a, _ in pairs])
    rb = np.array([ang(b["E"]) for _, b in pairs])
    rd = np.array([ang(a["E"] @ b["E"].T) for a, b in pairs])
    pa = np.array([np.linalg.norm(a["e_t"]) for a, _ in pairs])
    pb = np.array([np.linalg.norm(b["e_t"]) for _, b in pairs])
    pd = np.array([np.linalg.norm(a["e_t"] - b["e_t"]) for a, b in pairs])

    def frac(da, db, dd):
        return 1.0 - float(np.mean(dd ** 2)) / float(np.mean(da ** 2) + np.mean(db ** 2))

    return dict(n=len(pairs),
                rot_a=ra.mean(), rot_diff=rd.mean(), rot_frac=frac(ra, rb, rd),
                pos_a=pa.mean() * 1000, pos_diff=pd.mean() * 1000, pos_frac=frac(pa, pb, pd))


def main(cam: str, side: str, per_seq: int, stride: int, reuse: bool) -> None:
    cache = cache_path(side)
    if reuse and cache.exists():
        rows = pickle.loads(cache.read_bytes())
        print(f"reusing {len(rows)} cached frames")
    else:
        rows = collect(cam, side, per_seq, stride)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(rows))
    print(f"\n{len(rows)} frames over "
          f"{len({r['seq'] for r in rows})} sequences\n")

    print("Pairs of frames from different sequences showing the hand in the same pose.")
    print("'shared' is the fraction of squared error that cancels on differencing:")
    print("  1.0 = pure reproducible bias, the loop's assumption holds exactly")
    print("  0.0 = independent noise, differencing gains nothing and costs sqrt(2)\n")
    print(f"{'match tol':>18} {'pairs':>6} | {'rot err':>8} {'rot diff':>9} {'shared':>7} | "
          f"{'pos err':>8} {'pos diff':>9} {'shared':>7}")
    print("-" * 86)
    for rot_tol, pos_tol in ((5.0, 0.02), (10.0, 0.03), (15.0, 0.05), (25.0, 0.08), (40.0, 0.15)):
        r = analyse(rows, rot_tol, pos_tol)
        label = f"{rot_tol:.0f} deg, {pos_tol*100:.0f} cm"
        if r is None:
            print(f"{label:>18} {'--':>6}   (too few pairs)")
            continue
        print(f"{label:>18} {r['n']:6d} | {r['rot_a']:6.1f}d {r['rot_diff']:7.1f}d "
              f"{r['rot_frac']:+7.2f} | {r['pos_a']:6.1f}mm {r['pos_diff']:7.1f}mm "
              f"{r['pos_frac']:+7.2f}")

    # A reference point: how much of the error is a single global constant? That is the crudest
    # possible shared bias, and the loop can never beat it by less than it beats this.
    E = [r["E"] for r in rows]
    M = np.mean(np.stack(E), 0)
    U, _, Vt = np.linalg.svd(M)
    B = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    raw = np.mean([ang(x) for x in E])
    deb = np.mean([ang(B.T @ x) for x in E])
    bt = np.mean([r["e_t"] for r in rows], 0)
    rawt = np.mean([np.linalg.norm(r["e_t"]) for r in rows]) * 1000
    debt = np.mean([np.linalg.norm(r["e_t"] - bt) for r in rows]) * 1000
    print(f"\nsingle global offset removed: rotation {raw:.1f} -> {deb:.1f} deg, "
          f"position {rawt:.1f} -> {debt:.1f} mm")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--cam", default="105322251564")
    a.add_argument("--hand", default="right")
    a.add_argument("--per-seq", type=int, default=110)
    a.add_argument("--stride", type=int, default=3)
    a.add_argument("--reuse", action="store_true")
    args = a.parse_args()
    main(args.cam, args.hand, args.per_seq, args.stride, args.reuse)
