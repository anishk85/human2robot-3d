"""HaMeR against WiLoR on identical HO-Cap frames, scored against ground truth.

Both are ViTs regressing MANO parameters, and both receive the same crop from the same detector,
so the only variable is the model. HO-Cap appears in neither training set, which makes the
comparison fair for both: WiLoR trains on fourteen datasets, HaMeR on ten, and HaMeR's list is a
strict subset of WiLoR's.

Reported are the metrics that matter to us rather than only the field's standard one. PA-MPJPE
removes rotation before measuring, which is how a model can look near state of the art while its
gripper orientation is tens of degrees out, so TCP position and rotation error are reported
alongside it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

import hand_backends as hb
import tcp_frames as tf
from eval_ho3d import procrustes_align
from multiview import ROOT
from pnp_pose import place, solve_hand_pose


def K_of(serial: str) -> np.ndarray:
    c = yaml.safe_load(open(ROOT / "calibration" / "intrinsics" / f"{serial}.yaml"))["color"]
    return np.array([[c["fx"], 0, c["ppx"]], [0, c["fy"], c["ppy"]], [0, 0, 1]], np.float64)


def metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    pa = procrustes_align(pred, gt)
    return {
        "pa_mm": float(np.mean(np.linalg.norm(pa - gt, axis=1)) * 1000),
        "rr_mm": float(np.mean(np.linalg.norm((pred - pred[0]) - (gt - gt[0]), axis=1)) * 1000),
        "tcp_rot_deg": tf.rot_err_deg(tf.frame_three_point(pred), tf.frame_three_point(gt)),
    }


def main(seq: str, cam: str, side: str, n: int, stride: int, out_path: Path) -> None:
    K = K_of(cam)
    d = ROOT / "subject_1" / seq / cam
    want = 0 if side == "right" else 1

    det = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer=side)

    # Gather detections once, so both models see exactly the same crops and the comparison is
    # about the models rather than about detection luck.
    frames = []
    for lp in sorted(d.glob("label_*.npz"))[::stride][:n]:
        idx = lp.stem.split("_")[1]
        ip = d / f"color_{idx}.jpg"
        if not ip.exists():
            continue
        gt = np.load(lp, allow_pickle=True)["hand_joints_3d"][want].astype(np.float64)
        if not np.isfinite(gt).all() or np.allclose(gt, -1):
            continue
        img = cv2.imread(str(ip))
        hf = det(img)
        if not hf.ok:
            continue
        frames.append((idx, str(ip), gt, hf.uv.astype(np.float64)))
    del det
    torch.cuda.empty_cache()
    print(f"{len(frames)} frames with detections")

    rows = {idx: {"frame": idx} for idx, *_ in frames}

    # Two ViT-Huge models are about 2.7 GB each and will not both sit on an 8 GB card, so each
    # is loaded, run over every frame, and released before the next is built.
    for name in ("wilor", "hamer"):
        if name == "wilor":
            from wilor_full import WiLoRFull
            model = WiLoRFull()
            run = lambda img, uv: model(img, is_right=(side == "right"))
        else:
            from hamer_full import HaMeRFull
            model = HaMeRFull()
            run = lambda img, uv: model(img, np.concatenate([uv.min(0), uv.max(0)]),
                                        is_right=(side == "right"))
        for idx, ip, gt, uv in frames:
            r = run(cv2.imread(ip), uv)
            if r is None:
                continue
            J = r["joints_rel"].astype(np.float64)
            m = metrics(J - J[0] + gt[0], gt)       # wrist-anchored, so PA and RR are comparable
            sol = solve_hand_pose(J, uv, K.astype(np.float32), None)
            if sol is not None:
                P = place(J, *sol[:2])
                m["pnp_rot_deg"] = tf.rot_err_deg(tf.frame_three_point(P), tf.frame_three_point(gt))
                m["pnp_pos_mm"] = float(np.linalg.norm(P.mean(0) - gt.mean(0)) * 1000)
            rows[idx][name] = m
        del model, run
        torch.cuda.empty_cache()
        print(f"  {name} done")
    rows = list(rows.values())

    print(f"\n{len(rows)} frames from {seq} ({side} hand)\n")
    print(f"{'model':8s} {'PA-MPJPE':>10} {'RR-MPJPE':>10} {'TCP rot':>10} "
          f"{'PnP rot':>10} {'PnP pos':>10}")
    print("-" * 64)
    summary = {}
    for m in ("wilor", "hamer"):
        v = [r[m] for r in rows if m in r]
        if not v:
            continue
        summary[m] = {k: float(np.mean([x[k] for x in v if k in x]))
                      for k in ("pa_mm", "rr_mm", "tcp_rot_deg", "pnp_rot_deg", "pnp_pos_mm")}
        s = summary[m]
        print(f"{m:8s} {s['pa_mm']:8.1f}mm {s['rr_mm']:8.1f}mm {s['tcp_rot_deg']:7.1f}deg "
              f"{s['pnp_rot_deg']:7.1f}deg {s['pnp_pos_mm']:7.1f}mm")
    out_path.write_text(json.dumps({"per_frame": rows, "summary": summary}, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seq", default="20231025_170231")
    a.add_argument("--cam", default="105322251564")
    a.add_argument("--hand", default="right")
    a.add_argument("--n", type=int, default=30)
    a.add_argument("--stride", type=int, default=10)
    a.add_argument("--out", default="../data/out/hamer_vs_wilor.json")
    args = a.parse_args()
    main(args.seq, args.cam, args.hand, args.n, args.stride, Path(args.out))
