"""Object 6D pose from a single monocular frame, and how wrong it is.

This is box five of the pipeline. The object's pose is what the robot actually has to reproduce:
the hand is only the means by which the object got moved, so an error in the object's pose is the
error that survives into the task. HO-Cap ships per-frame `obj_poses` for four objects plus the
meshes themselves, which makes this measurable rather than merely plausible.

The estimator is deliberately the simplest thing that is honest about its inputs:

  depth        Depth Anything 3, monocular, no sensor depth anywhere in the loop
  mask         HO-Cap's `seg_mask`. This is ground truth, and it is an oracle: a real system
               needs SAM or similar here, and its errors would add to what is reported below.
               Using it isolates the pose stage, which is what we are trying to measure.
  mesh         HO-Cap's own cleaned mesh for the object class
  registration PCA gives a frame for the visible cloud and for the mesh; the two frames agree only
               up to axis permutation and sign, so all 24 right-handed candidates are tried and
               refined with trimmed ICP, and the one with the lowest residual wins.

Trimmed ICP matters here because a single view sees at most half an object, so most mesh vertices
have no counterpart in the cloud. Matching scene points to the mesh, rather than the reverse, and
discarding the worst quarter of correspondences keeps the unseen back of the object from dragging
the fit.

Two numbers are reported for depth: DA3 as it comes, which is what a real deployment gets, and DA3
rescaled to the sensor, which separates "the depth is the wrong size" from "the pose is turned the
wrong way".
"""
from __future__ import annotations

import argparse
import itertools
import json
import pickle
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


def load_mesh(name: str, n: int = 2000) -> np.ndarray:
    m = trimesh.load(MODELS / name / "cleaned_mesh_2000.obj", process=False, force="mesh")
    v = np.asarray(m.vertices, float)
    if len(v) > n:
        v = v[np.random.default_rng(0).choice(len(v), n, replace=False)]
    return v


def pca_frame(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = p.mean(0)
    _, _, Vt = np.linalg.svd(p - c, full_matrices=False)
    R = Vt.T
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    return c, R


def _candidates() -> list[np.ndarray]:
    """The 24 rotations relating two PCA frames: axis order times sign, keeping det +1."""
    out = []
    for perm in itertools.permutations(range(3)):
        for sx, sy, sz in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            M[0, perm[0]], M[1, perm[1]], M[2, perm[2]] = sx, sy, sz
            if np.linalg.det(M) > 0:
                out.append(M)
    return out


def trimmed_icp(src: np.ndarray, dst: np.ndarray, R: np.ndarray, t: np.ndarray,
                iters: int = 40, keep: float = 0.75) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit `dst` (the model) to `src` (the observed cloud), discarding the worst correspondences."""
    tree = cKDTree(dst)
    for _ in range(iters):
        q = (src - t) @ R                      # observed cloud expressed in model coordinates
        d, j = tree.query(q, k=1)
        n = max(10, int(len(q) * keep))
        sel = np.argsort(d)[:n]
        a, b = src[sel], dst[j[sel]]
        ca, cb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
        S = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
        R = U @ S @ Vt
        t = ca - cb @ R.T
    q = (src - t) @ R
    d, _ = tree.query(q, k=1)
    return R, t, float(np.sort(d)[:max(10, int(len(d) * keep))].mean())


def fit(cloud: np.ndarray, model: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    cc, Rc = pca_frame(cloud)
    cm, Rm = pca_frame(model)
    best = None
    for M in _candidates():
        R0 = Rc @ M @ Rm.T
        t0 = cc - cm @ R0.T
        R, t, e = trimmed_icp(cloud, model, R0, t0, iters=12)
        if best is None or e < best[2]:
            best = (R, t, e)
    R, t, e = trimmed_icp(cloud, model, best[0], best[1], iters=60)
    return R, t, e


def add_metric(model: np.ndarray, Ra: np.ndarray, ta: np.ndarray,
               Rb: np.ndarray, tb: np.ndarray) -> float:
    """Average Distance of model points: the pose metric the 6D literature actually reports."""
    return float(np.linalg.norm((model @ Ra.T + ta) - (model @ Rb.T + tb), axis=1).mean())


def ang(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def run(seq: str, cam: str, n: int, stride: int, out: Path, cache: Path) -> list[dict]:
    from da3_depth import DA3

    K = K_of(cam)
    d = ROOT / "subject_1" / seq / cam
    da3 = DA3()
    meshes: dict[str, np.ndarray] = {}

    rows = []
    for lp in sorted(d.glob("label_*.npz"))[::stride][:n]:
        idx = lp.stem.split("_")[1]
        ip = d / f"color_{idx}.jpg"
        dp = d / f"depth_{idx}.png"
        if not ip.exists():
            continue
        z = np.load(lp, allow_pickle=True)
        names = [str(s) for s in z["obj_class_names"]]
        img = cv2.imread(str(ip))
        seg = z["seg_mask"]
        pred = da3(img)
        depth = np.asarray(pred["depth"]).squeeze()
        if depth.shape != seg.shape:
            depth = cv2.resize(depth, (seg.shape[1], seg.shape[0]))

        sensor = None
        if dp.exists():
            raw = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)
            if raw is not None:
                sensor = raw.astype(float) / 1000.0

        for oi, name in enumerate(names):
            if not name.startswith("G"):
                continue
            m = seg == (oi + 1)
            if m.sum() < 400:
                continue
            if name not in meshes:
                if not (MODELS / name).exists():
                    continue
                meshes[name] = load_mesh(name)
            model = meshes[name]
            gtT = z["obj_poses"][oi]
            if not np.isfinite(gtT).all():
                continue
            Rg, tg = gtT[:3, :3], gtT[:3, 3]

            vs, us = np.nonzero(m)
            row = dict(frame=idx, obj=name, n_px=int(m.sum()))
            # "sensor" is not a candidate method, it is the control: the same fit on real
            # RealSense depth says whether the failure is the depth or the registration.
            for tag in ("da3", "da3_rescaled", "sensor"):
                zz = depth[vs, us].astype(float)
                s, b = 1.0, 0.0
                if tag == "sensor":
                    if sensor is None:
                        continue
                    zz = sensor[vs, us].astype(float)
                if tag == "da3_rescaled":
                    if sensor is None:
                        continue
                    sv = sensor[vs, us]
                    ok = np.isfinite(sv) & (sv > 0.05) & np.isfinite(zz) & (zz > 1e-6)
                    if ok.sum() < 100:
                        continue
                    # one scale and shift over the object only, a best case for monocular depth
                    A = np.stack([zz[ok], np.ones(ok.sum())], 1)
                    s, b = np.linalg.lstsq(A, sv[ok], rcond=None)[0]  # noqa: F841
                    zz = zz * s + b
                good = np.isfinite(zz) & (zz > 0.05) & (zz < 3.0)
                if good.sum() < 200:
                    continue
                uu, vv, zc = us[good], vs[good], zz[good]
                cloud = np.stack([(uu - K[0, 2]) / K[0, 0] * zc,
                                  (vv - K[1, 2]) / K[1, 1] * zc, zc], -1)
                if len(cloud) > 1500:
                    cloud = cloud[np.random.default_rng(0).choice(len(cloud), 1500, False)]

                # the supporting plane, from pixels that are neither object nor hand
                tv, tu = np.nonzero(seg == 0)
                sel = np.random.default_rng(0).choice(len(tv), min(4000, len(tv)), replace=False)
                tv, tu = tv[sel], tu[sel]
                tz = (sensor if tag == "sensor" else depth)[tv, tu].astype(float)
                if tag == "da3_rescaled":
                    tz = tz * s + b
                tok = np.isfinite(tz) & (tz > 0.05) & (tz < 3.0)
                table = np.stack([(tu[tok] - K[0, 2]) / K[0, 0] * tz[tok],
                                  (tv[tok] - K[1, 2]) / K[1, 1] * tz[tok], tz[tok]], -1)
                plane = fit_plane(table)

                R, t, e = fit(cloud, model)
                row[tag] = dict(
                    add_mm=add_metric(model, R, t, Rg, tg) * 1000,
                    rot_deg=ang(Rg.T @ R),
                    pos_mm=float(np.linalg.norm(t - tg) * 1000),
                    icp_mm=e * 1000,
                )
                bt = fit_tabletop(cloud, model, m, K, plane)
                if bt is not None:
                    row[tag + "_tabletop"] = dict(
                        add_mm=add_metric(model, bt["R"], bt["t"], Rg, tg) * 1000,
                        rot_deg=ang(Rg.T @ bt["R"]),
                        pos_mm=float(np.linalg.norm(bt["t"] - tg) * 1000),
                        icp_mm=bt["icp_mm"], iou=bt["iou"],
                        R=bt["R"].tolist(), t=bt["t"].tolist(),
                        Rg=Rg.tolist(), tg=tg.tolist(),
                    )
            if "da3" in row:
                rows.append(row)
        print(f"  {idx}: {len([r for r in rows if r['frame']==idx])} objects")

    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(rows))
    out.write_text(json.dumps(rows, indent=2))
    return rows


def report(rows: list[dict]) -> None:
    print(f"\n{len(rows)} object detections over {len({r['frame'] for r in rows})} frames\n")
    print("Oracle segmentation, oracle mesh. Depth is the only monocular part.\n")
    print(f"{'method':22} {'ADD':>9} {'rotation':>10} {'position':>10} {'ICP resid':>10}")
    print("-" * 60)
    for tag in ("da3", "da3_tabletop", "da3_rescaled", "da3_rescaled_tabletop",
                "sensor", "sensor_tabletop"):
        v = [r[tag] for r in rows if tag in r]
        if not v:
            continue
        print(f"{tag:22} {np.mean([x['add_mm'] for x in v]):7.1f}mm "
              f"{np.mean([x['rot_deg'] for x in v]):8.1f}deg "
              f"{np.mean([x['pos_mm'] for x in v]):8.1f}mm "
              f"{np.mean([x['icp_mm'] for x in v]):8.1f}mm")
    for tag in ("da3", "da3_tabletop", "da3_rescaled", "da3_rescaled_tabletop",
                "sensor", "sensor_tabletop"):
        v = [r[tag] for r in rows if tag in r]
        if not v:
            continue
        a = np.array([x["add_mm"] for x in v])
        print(f"\n{tag}: ADD median {np.median(a):.1f} mm, "
              f"under 20 mm on {100*np.mean(a<20):.0f}% of detections, "
              f"under 50 mm on {100*np.mean(a<50):.0f}%")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seq", default="20231025_170231")
    a.add_argument("--cam", default="105322251564")
    a.add_argument("--n", type=int, default=25)
    a.add_argument("--stride", type=int, default=30)
    a.add_argument("--out", default="../data/out/object_pose.json")
    a.add_argument("--cache", default="../data/out/object_pose.pkl")
    a.add_argument("--reuse", action="store_true")
    args = a.parse_args()
    cache = Path(args.cache)
    rows = pickle.loads(cache.read_bytes()) if (args.reuse and cache.exists()) else \
        run(args.seq, args.cam, args.n, args.stride, Path(args.out), cache)
    report(rows)
