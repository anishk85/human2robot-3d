"""Accuracy of the actual pipeline output: the virtual TCP a robot policy would consume.

Joint error is a proxy. What the downstream policy actually receives is

    TCP position (metres) | 6D rotation | aperture | grasp flag

so those are what must be accurate. Ground truth here is the same TCP construction applied to
the dataset's ground-truth joints, which isolates our *estimation* error from any error in the
TCP definition itself: if both sides use the same formula, what is left is purely how well the
hand was perceived.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

import depth_backends as dep
import hand_backends as hb
import tcp as tcpmod
from eval_ho3d import procrustes_align

ROOT = Path(__file__).resolve().parents[2] / "third_party" / "hocap" / "datasets"


def K_of(serial: str) -> np.ndarray:
    c = yaml.safe_load(open(ROOT / "calibration" / "intrinsics" / f"{serial}.yaml"))["color"]
    return np.array([[c["fx"], 0, c["ppx"]], [0, c["fy"], c["ppy"]], [0, 0, 1]], np.float32)


def tcp_of(joints: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """(position, rotation, aperture, closure) from 21 joints, exactly as the pipeline builds it."""
    p, R, _ = tcpmod.tcp_from_hand(joints.astype(np.float32), 0.015, 0.095)
    ap = tcpmod.scale_free_aperture(joints.astype(np.float32))
    cl = tcpmod.closure_signal(joints.astype(np.float32))
    return p, R, ap, cl


def rot_err_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    c = (np.trace(R1.T @ R2) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def main(seq: str, serial: str, side: str, n: int, stride: int, out: Path) -> None:
    K = K_of(serial)
    d = ROOT / "subject_1" / seq / serial
    det = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer=side)
    depth_model = dep.DepthAnythingV2Metric()
    from wilor_full import WiLoRFull
    wf = WiLoRFull()
    want = 0 if side == "right" else 1

    rows = []
    for lp in sorted(d.glob("label_*.npz"))[::stride][:n]:
        idx = lp.stem.split("_")[1]
        ip = d / f"color_{idx}.jpg"
        if not ip.exists():
            continue
        img = cv2.imread(str(ip))
        gtj = np.load(lp, allow_pickle=True)["hand_joints_3d"][want].astype(np.float64)
        if not np.isfinite(gtj).all() or np.allclose(gtj, -1):
            continue
        hf = det(img)
        if not hf.ok:
            continue

        gp, gR, gap, gcl = tcp_of(gtj)
        rec = {"frame": idx}

        # depth lifting
        z = dep.sample_depth(depth_model(img), hf.uv)
        pts = dep.unproject(hf.uv, z, K)
        s = dep.ADULT_HAND_SPAN_M / max(np.linalg.norm(pts[12] - pts[0]), 1e-6)
        pts = dep.unproject(hf.uv, z * s, K)
        p, R, ap, cl = tcp_of(pts)
        rec["depth_lift"] = dict(pos=float(np.linalg.norm(p - gp) * 1000), rot=rot_err_deg(R, gR),
                                 ap=float(abs(ap - gap)), cl=float(abs(cl - gcl)))
        # the same, but with global placement removed, since a fixed RGB-D rig would supply it
        pa = procrustes_align(pts, gtj)
        p2, R2, ap2, cl2 = tcp_of(pa)
        rec["depth_lift_aligned"] = dict(pos=float(np.linalg.norm(p2 - gp) * 1000),
                                         rot=rot_err_deg(R2, gR), ap=float(abs(ap2 - gap)),
                                         cl=float(abs(cl2 - gcl)))

        r = wf(img, is_right=(side == "right"))
        if r is not None:
            jr = r["joints_rel"]
            aligned = jr - jr[0] + gtj[0]          # wrist-anchored: rig gives global placement
            p3, R3, ap3, cl3 = tcp_of(aligned)
            rec["wilor_full"] = dict(pos=float(np.linalg.norm(p3 - gp) * 1000),
                                     rot=rot_err_deg(R3, gR), ap=float(abs(ap3 - gap)),
                                     cl=float(abs(cl3 - gcl)))
        rows.append(rec)

    print(f"\n{len(rows)} frames from {seq} ({side} hand)\n")
    print(f"{'method':22s} {'TCP position':>14} {'TCP rotation':>14} {'aperture':>10} {'closure':>9}")
    print("-" * 74)
    summary = {}
    for m in ("depth_lift", "depth_lift_aligned", "wilor_full"):
        v = [r[m] for r in rows if m in r]
        if not v:
            continue
        summary[m] = {k: float(np.mean([x[k] for x in v])) for k in ("pos", "rot", "ap", "cl")}
        summary[m]["pos_median"] = float(np.median([x["pos"] for x in v]))
        summary[m]["rot_median"] = float(np.median([x["rot"] for x in v]))
        print(f"{m:22s} {summary[m]['pos']:11.1f} mm {summary[m]['rot']:11.1f} deg "
              f"{summary[m]['ap']:9.3f} {summary[m]['cl']:8.3f}")
    out.write_text(json.dumps({"per_frame": rows, "summary": summary}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seq", default="20231025_170231")
    a.add_argument("--serial", default="105322251564")
    a.add_argument("--hand", default="right")
    a.add_argument("--n", type=int, default=40)
    a.add_argument("--stride", type=int, default=8)
    a.add_argument("--out", default="../data/out/tcp_eval.json")
    args = a.parse_args()
    main(args.seq, args.serial, args.hand, args.n, args.stride, Path(args.out))
