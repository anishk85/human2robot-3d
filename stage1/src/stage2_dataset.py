"""Build the stage-2 bake-off dataset from HO-Cap.

Stage 1 asked how well a hand can be reconstructed. Stage 2 asks a different question: given the
scene, what should the robot do next, and which *representation* of the scene makes that question
easiest to answer. `design_space.md` lists six candidates; they share stage 1 entirely and differ
only in what is handed to the policy, so the honest way to choose is to race them on one dataset
with one policy and one training budget.

Two decisions keep the race fair.

The TCP comes from HO-Cap's ground-truth hand joints rather than from WiLoR. Stage 1's error is
real and measured elsewhere, but feeding it in here would add the same noise to every candidate
while making the comparison harder to read; the question is which representation is better, not how
good our hand tracker is.

The held-out split is by *sequence*, not by frame. Neighbouring frames of one demonstration are
nearly identical, so a random frame split would let a policy memorise the demonstration it is being
tested on and every candidate would look excellent.

What each frame stores is the raw material for all candidates at once: the depth cloud, the GT
object poses, the segmentation, the TCP and the hand joints. The adapters in `stage2_bakeoff.py`
turn that into each candidate's own observation.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np
import yaml

import tcp_frames as tf
from multiview import ROOT
from tcp import scale_free_aperture, tcp_from_hand

CAM = "105322251564"
HAND_ID = 5


def K_of(serial: str) -> np.ndarray:
    c = yaml.safe_load(open(ROOT / "calibration" / "intrinsics" / f"{serial}.yaml"))["color"]
    return np.array([[c["fx"], 0, c["ppx"]], [0, c["fy"], c["ppy"]], [0, 0, 1]], float)


def cams_with_labels(seq_dir: Path) -> list[str]:
    return sorted(d.name for d in seq_dir.iterdir()
                  if d.is_dir() and any(d.glob("label_*.npz")))


def main(stride: int, limit: int, n_points: int, out: Path, max_cams: int) -> None:
    from da3_depth import DA3

    da3 = DA3()
    rng = np.random.default_rng(0)
    frames = []

    for seq in sorted(p.name for p in (ROOT / "subject_1").iterdir() if p.is_dir()):
        sd = ROOT / "subject_1" / seq
        if not sd.is_dir():
            continue
        # Several cameras see the same demonstration. They add no new motion, but they do add
        # viewpoints, which is what makes the viewpoint-invariance question answerable here.
        for cam in cams_with_labels(sd)[:max_cams]:
            d = sd / cam
            K = K_of(cam)
            labels = sorted(d.glob("label_*.npz"))[::stride][:limit]
            if not labels:
                continue
            got = 0
            for lp in labels:
                idx = lp.stem.split("_")[1]
                ip = d / f"color_{idx}.jpg"
                dp = d / f"depth_{idx}.png"
                if not ip.exists():
                    continue
                z = np.load(lp, allow_pickle=True)
                hands = z["hand_joints_3d"]
                which = [i for i in range(hands.shape[0])
                         if np.isfinite(hands[i]).all() and not np.allclose(hands[i], -1)]
                if not which:
                    continue
                J = hands[which[0]].astype(np.float64)
                img = cv2.imread(str(ip))
                seg = z["seg_mask"]

                # Prefer the real sensor depth where the sequence has it, and fall back to DA3 scaled
                # to the table otherwise. Which one was used is recorded, since two of the sequences
                # ship no depth at all and that is a property of the data, not of a candidate.
                depth, src = None, None
                if dp.exists():
                    raw = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)
                    if raw is not None:
                        depth, src = raw.astype(np.float64) / 1000.0, "sensor"
                if depth is None:
                    dm = np.asarray(da3(img)["depth"]).squeeze()
                    if dm.shape != seg.shape:
                        dm = cv2.resize(dm, (seg.shape[1], seg.shape[0]))
                    # anchor the arbitrary monocular scale on the hand, whose size we know
                    med = float(np.median(dm[seg == HAND_ID])) if (seg == HAND_ID).any() else None
                    depth = dm * (float(np.linalg.norm(J.mean(0))) / med) if med else dm
                    src = "da3"

                h, w = seg.shape
                vs, us = np.mgrid[0:h:2, 0:w:2]
                zz = depth[vs, us]
                ok = np.isfinite(zz) & (zz > 0.05) & (zz < 3.0)
                pts = np.stack([(us[ok] - K[0, 2]) / K[0, 0] * zz[ok],
                                (vs[ok] - K[1, 2]) / K[1, 1] * zz[ok], zz[ok]], -1)
                lbl = seg[vs, us][ok]
                if len(pts) > n_points:
                    sel = rng.choice(len(pts), n_points, replace=False)
                    pts, lbl = pts[sel], lbl[sel]

                p_tcp, R_tcp, _ = tcp_from_hand(J.astype(np.float32), 0.015, 0.095)
                frames.append(dict(
                    seq=seq, cam=cam, idx=int(idx), depth_src=src,
                    pts=pts.astype(np.float32), lbl=lbl.astype(np.int8),
                    tcp_p=p_tcp.astype(np.float32), tcp_R=R_tcp.astype(np.float32),
                    ap=float(scale_free_aperture(J.astype(np.float32))),
                    joints=J.astype(np.float32),
                    obj_poses=z["obj_poses"].astype(np.float32),
                    obj_names=[str(s) for s in z["obj_class_names"]],
                ))
                got += 1
            print(f"  {seq} / {cam}: {got} frames "
                  f"({frames[-1]['depth_src'] if got else '-'})", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pickle.dumps(frames))
    seqs = sorted({f["seq"] for f in frames})
    print(f"\n{len(frames)} frames over {len(seqs)} sequences -> {out}")
    for s in seqs:
        sub = [f for f in frames if f["seq"] == s]
        print(f"  {s}: {len(sub):4d} frames, depth from {sub[0]['depth_src']}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--stride", type=int, default=4)
    a.add_argument("--limit", type=int, default=220)
    a.add_argument("--points", type=int, default=4096)
    a.add_argument("--out", default="../data/out/stage2_frames.pkl")
    a.add_argument("--max-cams", type=int, default=3)
    args = a.parse_args()
    main(args.stride, args.limit, args.points, Path(args.out), args.max_cams)
