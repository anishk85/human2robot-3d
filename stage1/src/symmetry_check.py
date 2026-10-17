"""Are these objects rotationally symmetric? If so, ADD and rotation error are the wrong metrics.

A 120 degree rotation error alongside a low surface residual is the signature of either a broken
registration or a symmetric object, and the two demand opposite responses. For a symmetric object
there is no unique correct rotation: a can turned about its axis is the same can, so any fit that
reproduces the surface is right and the rotation number is an artefact of comparing against one
arbitrary labelled pose. The pose literature handles this with ADD-S, which measures the distance
from each model point to the *nearest* point of the other pose rather than to its counterpart.

This measures symmetry directly, by rotating each mesh onto itself and seeing how far the surface
moves, then rescores the fits with ADD-S so the two explanations can be told apart.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from multiview import ROOT

MODELS = ROOT / "models_tmp" / "models"


def self_symmetry(v: np.ndarray, n_ax: int = 200) -> list[tuple[float, float, np.ndarray]]:
    """Smallest surface displacement achievable by a non-trivial rotation about the centroid."""
    c = v.mean(0)
    p = v - c
    tree = cKDTree(p)
    diag = float(np.linalg.norm(p.max(0) - p.min(0)))
    rng = np.random.default_rng(0)
    out = []
    axes = rng.normal(size=(n_ax, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    for ax in axes:
        for deg in (60, 90, 120, 180):
            th = np.radians(deg)
            Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            R = np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
            d, _ = tree.query(p @ R.T, k=1)
            out.append((float(d.mean() / diag), float(deg), ax))
    out.sort(key=lambda x: x[0])
    return out


def add_s(model: np.ndarray, Ra, ta, Rb, tb) -> float:
    """ADD-S: nearest-point distance, the metric used when the object has symmetries."""
    A = model @ np.asarray(Ra).T + np.asarray(ta)
    B = model @ np.asarray(Rb).T + np.asarray(tb)
    return float(cKDTree(B).query(A, k=1)[0].mean())


def main() -> None:
    print("Self-symmetry: how far the surface moves when the mesh is rotated onto itself,")
    print("as a fraction of its diagonal. Below about 5 percent the rotation is unobservable.\n")
    meshes = {}
    for name in ("G10_1", "G10_2", "G10_3", "G10_4"):
        if not (MODELS / name).exists():
            continue
        v = np.asarray(trimesh.load(MODELS / name / "cleaned_mesh_2000.obj", process=False,
                                    force="mesh").vertices, float)
        meshes[name] = v
        best = self_symmetry(v)[:3]
        ext = v.max(0) - v.min(0)
        print(f"{name}  extent {ext[0]*100:.1f} x {ext[1]*100:.1f} x {ext[2]*100:.1f} cm")
        for frac, deg, ax in best:
            print(f"    {deg:5.0f} deg about [{ax[0]:+.2f} {ax[1]:+.2f} {ax[2]:+.2f}]"
                  f"  ->  surface moves {frac*100:5.1f}% of the diagonal")

    p = Path("../data/out/object_pose.json")
    if not p.exists():
        return
    rows = json.loads(p.read_text())
    print("\nRescoring the fits with ADD-S, which ignores symmetry-equivalent rotations:\n")
    print(f"{'method':24} {'ADD':>9} {'ADD-S':>9} {'ADD-S < 20mm':>14} {'< 50mm':>9}")
    print("-" * 70)
    for tag in ("da3_rescaled_tabletop", "sensor_tabletop"):
        vals = []
        for r in rows:
            if tag not in r or r["obj"] not in meshes or "R" not in r[tag]:
                continue
            m = meshes[r["obj"]]
            e = r[tag]
            vals.append((e["add_mm"],
                         add_s(m, e["R"], e["t"], e["Rg"], e["tg"]) * 1000))
        if not vals:
            continue
        a = np.array(vals)
        print(f"{tag:24} {a[:,0].mean():7.1f}mm {a[:,1].mean():7.1f}mm "
              f"{100*np.mean(a[:,1]<20):12.0f}% {100*np.mean(a[:,1]<50):7.0f}%")


if __name__ == "__main__":
    main()
