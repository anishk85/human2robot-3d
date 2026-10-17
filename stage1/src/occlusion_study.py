"""Box six: how much is an occlusion prior actually worth?

The pipeline proposes training a pose prior on HOT3D and ARCTIC to fill the frames where the hand
covers the object. Both datasets are gated, and both sit inside WiLoR's training mix, so training
on them and evaluating anywhere near them reintroduces the contamination we spent this project
getting away from. Before paying either cost it is worth asking what the prior has to beat.

HO-Cap answers that on its own. It has dense per-frame object poses and a segmentation mask that
labels the hand separately, so for every frame we can measure how much of each object the hand is
covering, and we can measure what a trivial prior achieves on exactly those frames. The baseline is
constant velocity: take the object's motion from the last two frames in which it was visible and
extrapolate. If that holds to a few millimetres across the occlusions that actually occur, a
learned prior has very little room; if it diverges after three frames, the prior is the right call
and we know the gap it has to close.

Occlusion is measured against the object's own projected silhouette rather than against the image,
because what matters is the fraction of the object that is hidden, not how large it looks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
import yaml

from multiview import ROOT
from object_fit import silhouette

MODELS = ROOT / "models_tmp" / "models"
HAND_ID = 5


def K_of(serial: str) -> np.ndarray:
    c = yaml.safe_load(open(ROOT / "calibration" / "intrinsics" / f"{serial}.yaml"))["color"]
    return np.array([[c["fx"], 0, c["ppx"]], [0, c["fy"], c["ppy"]], [0, 0, 1]], float)


def ang(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def collect(seq: str, cam: str, stride: int, limit: int) -> dict:
    K = K_of(cam)
    d = ROOT / "subject_1" / seq / cam
    meshes: dict[str, np.ndarray] = {}
    tracks: dict[str, list] = {}

    for lp in sorted(d.glob("label_*.npz"))[::stride][:limit]:
        idx = int(lp.stem.split("_")[1])
        z = np.load(lp, allow_pickle=True)
        seg = z["seg_mask"]
        names = [str(s) for s in z["obj_class_names"]]
        for oi, name in enumerate(names):
            if not name.startswith("G") or not (MODELS / name).exists():
                continue
            T = z["obj_poses"][oi]
            if not np.isfinite(T).all():
                continue
            if name not in meshes:
                m = trimesh.load(MODELS / name / "cleaned_mesh_2000.obj", process=False,
                                 force="mesh")
                meshes[name] = np.asarray(m.vertices, float)
            model = meshes[name]
            sil = silhouette(model, T[:3, :3], T[:3, 3], K, seg.shape)
            if sil.sum() < 200:
                continue
            vis = (seg == (oi + 1)) & sil
            by_hand = (seg == HAND_ID) & sil
            tracks.setdefault(name, []).append(dict(
                idx=idx, T=T.astype(float),
                occ=1.0 - float(vis.sum()) / float(sil.sum()),
                occ_hand=float(by_hand.sum()) / float(sil.sum()),
                sil_px=int(sil.sum()),
            ))
    return dict(tracks=tracks, meshes={k: v for k, v in meshes.items()})


def add(model, Ra, ta, Rb, tb) -> float:
    return float(np.linalg.norm((model @ Ra.T + ta) - (model @ Rb.T + tb), axis=1).mean())


def main(seq: str, cam: str, stride: int, limit: int, thresh: float, out: Path) -> None:
    data = collect(seq, cam, stride, limit)
    tracks, meshes = data["tracks"], data["meshes"]
    allocc = np.array([r["occ_hand"] for v in tracks.values() for r in v])
    print(f"{len(allocc)} object-frames over {len(tracks)} objects, "
          f"sampled every {stride} frames\n")
    print("How much of each object the hand covers:")
    for q in (50, 75, 90, 95, 99):
        print(f"  {q}th percentile {np.percentile(allocc, q)*100:5.1f}%")
    print(f"  frames above {thresh*100:.0f}% hand occlusion: "
          f"{100*np.mean(allocc > thresh):.1f}%\n")

    # The constant-velocity baseline, evaluated on gaps of occluded frames.
    rows = []
    for name, tr in tracks.items():
        tr = sorted(tr, key=lambda r: r["idx"])
        model = meshes[name]
        visible = [i for i, r in enumerate(tr) if r["occ_hand"] <= thresh]
        for i, r in enumerate(tr):
            if r["occ_hand"] <= thresh:
                continue
            prev = [j for j in visible if j < i]
            if len(prev) < 2:
                continue
            a, b = tr[prev[-2]], tr[prev[-1]]
            gap = i - prev[-1]
            span = prev[-1] - prev[-2]
            if span < 1:
                continue
            # constant velocity on translation, constant angular velocity on rotation
            v = (b["T"][:3, 3] - a["T"][:3, 3]) / span
            t_hat = b["T"][:3, 3] + v * gap
            dR = a["T"][:3, :3].T @ b["T"][:3, :3]
            rv, _ = cv2.Rodrigues(dR)
            R_hat = b["T"][:3, :3] @ cv2.Rodrigues(rv * (gap / span))[0]
            rows.append(dict(
                obj=name, gap=int(gap), occ=float(r["occ_hand"]),
                cv_add_mm=add(model, R_hat, t_hat, r["T"][:3, :3], r["T"][:3, 3]) * 1000,
                cv_rot_deg=ang(r["T"][:3, :3].T @ R_hat),
                # the alternative a prior must also beat: assume it simply did not move
                hold_add_mm=add(model, b["T"][:3, :3], b["T"][:3, 3],
                                r["T"][:3, :3], r["T"][:3, 3]) * 1000,
                hold_rot_deg=ang(r["T"][:3, :3].T @ b["T"][:3, :3]),
            ))

    if not rows:
        print("no occluded frames with enough visible history")
        return
    print(f"{len(rows)} occluded object-frames with usable history\n")
    print(f"{'gap (samples)':>14} {'n':>5} {'hold ADD':>10} {'const-vel ADD':>14} "
          f"{'hold rot':>10} {'const-vel rot':>14}")
    print("-" * 72)
    g = np.array([r["gap"] for r in rows])
    for lo, hi in ((1, 1), (2, 2), (3, 4), (5, 8), (9, 1000)):
        sel = [r for r, gg in zip(rows, g) if lo <= gg <= hi]
        if len(sel) < 3:
            continue
        lbl = f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 1000 else f"{lo}+")
        print(f"{lbl:>14} {len(sel):5d} "
              f"{np.mean([r['hold_add_mm'] for r in sel]):8.1f}mm "
              f"{np.mean([r['cv_add_mm'] for r in sel]):12.1f}mm "
              f"{np.mean([r['hold_rot_deg'] for r in sel]):8.1f}deg "
              f"{np.mean([r['cv_rot_deg'] for r in sel]):12.1f}deg")
    out.write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {out}")
    print("A learned prior has to beat the better of these two columns on each gap length.")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seq", default="20231025_170231")
    a.add_argument("--cam", default="105322251564")
    a.add_argument("--stride", type=int, default=5)
    a.add_argument("--limit", type=int, default=200)
    a.add_argument("--thresh", type=float, default=0.3)
    a.add_argument("--out", default="../data/out/occlusion_study.json")
    args = a.parse_args()
    main(args.seq, args.cam, args.stride, args.limit, args.thresh, Path(args.out))
