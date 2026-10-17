"""The loop's real assumption: does the tracker's bias survive replacing the hand with a gripper?

Everything measured so far about the self-correcting loop used one tracker on two *human* videos,
and found that position error is about ninety percent reproducible. But the loop does not difference
two human videos. It differences a human demonstration against a robot attempt, and between those
two the pixels around the object change completely: a hand becomes a gripper. If the tracker's bias
is a property of the scene geometry it survives that; if it is a property of what the hand looks
like, it does not, and the whole loop collapses.

Phantom gives the controlled version of this experiment. The robotised frames are the same scene,
the same camera and the same ground truth, with the hand inpainted away and a gripper drawn at the
virtual TCP. Only the appearance changed. So running the object tracker on both and comparing the
errors isolates exactly the quantity in question, with none of the confounds a real robot attempt
would bring (different trajectory, different lighting, different day).

The segmentation mask is held fixed between the two runs, which is deliberate: it keeps the
comparison about the depth and the fit rather than about segmentation reacting to the new pixels.
That makes this a best case, and it is worth reading the result as an upper bound.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
import yaml
from scipy.spatial import cKDTree

from multiview import ROOT
from object_fit import fit_plane, fit_tabletop

MODELS = ROOT / "models_tmp" / "models"


def K_of(serial: str) -> np.ndarray:
    c = yaml.safe_load(open(ROOT / "calibration" / "intrinsics" / f"{serial}.yaml"))["color"]
    return np.array([[c["fx"], 0, c["ppx"]], [0, c["fy"], c["ppy"]], [0, 0, 1]], float)


# The held object is the most occluded one, so a generous minimum-size gate silently excludes
# exactly the frames this test exists to measure: at 32 to 49 percent hand occlusion the object's
# visible mask falls to 250-350 pixels. The gates are set low enough to keep those frames, which
# makes the fits noisier; that noise is reported rather than hidden, since a noisier fit on both
# videos still answers whether the error is shared.
# Expressed against the full-resolution image, then scaled with the working resolution: a fixed
# pixel count is a moving target once the frames are resized, and at scale 0.55 a 120 pixel gate
# silently became a 400 pixel one, cutting out the occluded object all over again.
MIN_PX_FULL = 200
MIN_PX = MIN_PX_FULL


def cloud_from(depth, mask, K, rng, n=1500):
    vs, us = np.nonzero(mask)
    if len(vs) < MIN_PX:
        return None
    z = depth[vs, us].astype(float)
    ok = np.isfinite(z) & (z > 0.05) & (z < 3.0)
    if ok.sum() < MIN_PX:
        return None
    u, v, zc = us[ok], vs[ok], z[ok]
    c = np.stack([(u - K[0, 2]) / K[0, 0] * zc, (v - K[1, 2]) / K[1, 1] * zc, zc], -1)
    return c[rng.choice(len(c), min(n, len(c)), replace=False)]


def main(seq: str, cam: str, start: int, n: int, step: int, scale: float, robo: Path,
         out: Path) -> None:
    global MIN_PX
    MIN_PX = max(40, int(MIN_PX_FULL * scale * scale))
    from da3_depth import DA3

    K = K_of(cam) * scale
    K[2, 2] = 1.0
    d = ROOT / "subject_1" / seq / cam
    files = sorted(d.glob("color_*.jpg"))[start:start + n * step:step]
    da3 = DA3()
    rng = np.random.default_rng(0)
    meshes: dict[str, np.ndarray] = {}

    # Phantom drops frames whose hand reconstruction failed, so the i-th robotised image is not
    # the i-th source frame. Pair them through the manifest it writes, not by position.
    man = robo / "manifest.json"
    if man.exists():
        pairs = [(robo / k, d / f"color_{v}.jpg", d / f"label_{v}.npz")
                 for k, v in json.loads(man.read_text()).items()]
    else:
        pairs = [(robo / f"robotised_{i:04d}.jpg", ip,
                  d / f"label_{ip.stem.split('_')[1]}.npz") for i, ip in enumerate(files)]

    rows = []
    for i, (rp, ip, lp) in enumerate(pairs):
        if not rp.exists() or not lp.exists() or not ip.exists():
            continue
        z = np.load(lp, allow_pickle=True)
        names = [str(s) for s in z["obj_class_names"]]
        human = cv2.resize(cv2.imread(str(ip)), None, fx=scale, fy=scale)
        robot = cv2.imread(str(rp))
        if robot.shape != human.shape:
            robot = cv2.resize(robot, (human.shape[1], human.shape[0]))
        seg = cv2.resize(z["seg_mask"], (human.shape[1], human.shape[0]),
                         interpolation=cv2.INTER_NEAREST)

        depths = {}
        for tag, img in (("human", human), ("robot", robot)):
            dm = np.asarray(da3(img)["depth"]).squeeze()
            if dm.shape != seg.shape:
                dm = cv2.resize(dm, (seg.shape[1], seg.shape[0]))
            # one scale and shift per image, so the two are on a common footing
            depths[tag] = dm

        # tie the two depth maps to the same scale using the table, which is present in both and
        # unchanged by the swap; otherwise the comparison measures DA3's arbitrary scale, not bias
        ref = None
        for tag in ("human", "robot"):
            tv, tu = np.nonzero(seg == 0)
            s = rng.choice(len(tv), min(4000, len(tv)), replace=False)
            vals = depths[tag][tv[s], tu[s]]
            vals = vals[np.isfinite(vals) & (vals > 1e-6)]
            med = float(np.median(vals))
            if ref is None:
                ref = med
            depths[tag] = depths[tag] * (ref / med)

        planes = {}
        for tag in ("human", "robot"):
            tv, tu = np.nonzero(seg == 0)
            s = rng.choice(len(tv), min(4000, len(tv)), replace=False)
            planes[tag] = fit_plane(cloud_from(depths[tag], np.isin(
                np.arange(seg.size).reshape(seg.shape), []) | (seg == 0), K, rng, 4000))

        for oi, name in enumerate(names):
            if not name.startswith("G") or not (MODELS / name).exists():
                continue
            m = seg == (oi + 1)
            if m.sum() < MIN_PX:
                continue
            T = z["obj_poses"][oi]
            if not np.isfinite(T).all():
                continue
            if name not in meshes:
                meshes[name] = np.asarray(trimesh.load(
                    MODELS / name / "cleaned_mesh_2000.obj", process=False,
                    force="mesh").vertices, float)
            model = meshes[name]
            row = dict(frame=ip.stem.split("_")[1], obj=name)
            for tag in ("human", "robot"):
                cl = cloud_from(depths[tag], m, K, rng)
                if cl is None:
                    continue
                b = fit_tabletop(cl, model, m, K, planes[tag])
                if b is None:
                    continue
                A = model @ b["R"].T + b["t"]
                B = model @ T[:3, :3].T + T[:3, 3]
                row[tag] = dict(
                    add_s_mm=float(cKDTree(B).query(A, k=1)[0].mean() * 1000),
                    e=(b["t"] - T[:3, 3]).tolist(),      # the error vector, which is what cancels
                )
            if "human" in row and "robot" in row:
                rows.append(row)
        print(f"  frame {i+1}/{len(pairs)}: {len(rows)} paired fits so far")

    if not rows:
        print("no paired fits")
        return
    out.write_text(json.dumps(rows, indent=2))

    A = np.array([r["human"]["e"] for r in rows])
    B = np.array([r["robot"]["e"] for r in rows])
    print(f"\n{len(rows)} paired object fits, same scene, hand replaced by a gripper\n")
    print(f"{'':16} {'human video':>13} {'robot video':>13}")
    print("-" * 46)
    print(f"{'ADD-S':16} {np.mean([r['human']['add_s_mm'] for r in rows]):11.1f}mm "
          f"{np.mean([r['robot']['add_s_mm'] for r in rows]):11.1f}mm")
    print()
    print(f"{'axis':10} {'human':>9} {'robot':>9} {'differenced':>13} {'shared f':>10}")
    print("-" * 56)
    for i, nm in enumerate(("image x", "image y", "depth")):
        a, b = A[:, i] * 1000, B[:, i] * 1000
        f = 1.0 - float(np.mean((a - b) ** 2)) / float(np.mean(a ** 2) + np.mean(b ** 2))
        print(f"{nm:10} {np.sqrt(np.mean(a**2)):7.1f}mm {np.sqrt(np.mean(b**2)):7.1f}mm "
              f"{np.sqrt(np.mean((a-b)**2)):11.1f}mm {f:+10.2f}")
    na = np.linalg.norm(A, axis=1) * 1000
    nb = np.linalg.norm(B, axis=1) * 1000
    nd = np.linalg.norm(A - B, axis=1) * 1000
    f = 1.0 - float(np.mean(nd ** 2)) / float(np.mean(na ** 2) + np.mean(nb ** 2))
    print(f"\noverall position error {na.mean():.1f} mm human, {nb.mean():.1f} mm robot, "
          f"{nd.mean():.1f} mm differenced, shared fraction {f:+.2f}")
    print("\nAbove 0.5 the loop survives the embodiment swap; below it, the bias was a property")
    print("of what the hand looked like and differencing a robot attempt will not cancel it.")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seq", default="20231025_170231")
    a.add_argument("--cam", default="105322251564")
    a.add_argument("--start", type=int, default=80)
    a.add_argument("--n", type=int, default=16)
    a.add_argument("--step", type=int, default=4)
    a.add_argument("--scale", type=float, default=0.75)
    a.add_argument("--robo", default="../data/out/robotised")
    a.add_argument("--out", default="../data/out/loop_appearance.json")
    args = a.parse_args()
    main(args.seq, args.cam, args.start, args.n, args.step, args.scale,
         Path(args.robo), Path(args.out))
