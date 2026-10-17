"""Split the embodiment-swap result by whether the hand was anywhere near the object.

A high shared fraction across the swap is only meaningful for objects the swap actually changed.
Phantom erases the hand and draws a gripper, so for an object sitting untouched on the far side of
the table the two images are identical pixel for pixel, the tracker sees the same input twice, and
its errors agree trivially. Those rows inflate the number without saying anything about whether the
bias survives a change of embodiment.

What the loop needs is the figure for objects the hand was on, since those are the ones whose pixels
differ between the two videos, and the manipulated object is the one whose trajectory the whole loop
exists to correct.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import trimesh
import yaml

from multiview import ROOT
from object_fit import silhouette

MODELS = ROOT / "models_tmp" / "models"
SEQ, CAM, HAND_ID = "20231025_170231", "105322251564", 5

GROUPS = [
    ("hand touching or overlapping (>0%)", lambda r: r["occ"] > 0.0),
    ("hand within 50 px", lambda r: r["hand_px"] < 50),
    ("hand within 150 px", lambda r: r["hand_px"] < 150),
    ("hand far away (>150 px)", lambda r: r["hand_px"] >= 150),
    ("all", lambda r: True),
]


def annotate(rows: list[dict]) -> list[dict]:
    """Add, per row, how close the hand came to the object and how much of it it covered."""
    c = yaml.safe_load(open(ROOT / "calibration" / "intrinsics" / f"{CAM}.yaml"))["color"]
    K = np.array([[c["fx"], 0, c["ppx"]], [0, c["fy"], c["ppy"]], [0, 0, 1]], float)
    d = ROOT / "subject_1" / SEQ / CAM
    meshes: dict[str, np.ndarray] = {}
    for r in rows:
        z = np.load(d / f"label_{r['frame']}.npz", allow_pickle=True)
        names = [str(s) for s in z["obj_class_names"]]
        oi = names.index(r["obj"])
        seg = z["seg_mask"]
        if r["obj"] not in meshes:
            meshes[r["obj"]] = np.asarray(trimesh.load(
                MODELS / r["obj"] / "cleaned_mesh_2000.obj", process=False,
                force="mesh").vertices, float)
        T = z["obj_poses"][oi]
        sil = silhouette(meshes[r["obj"]], T[:3, :3], T[:3, 3], K, seg.shape)
        hv, hu = np.nonzero(seg == HAND_ID)
        ov, ou = np.nonzero(sil)
        if len(hv) and len(ov):
            # subsample the object outline; the nearest-hand-pixel distance does not need
            # every point and the full cross product is large
            dist = float(np.sqrt((hu[:, None] - ou[None, ::7]) ** 2 +
                                 (hv[:, None] - ov[None, ::7]) ** 2).min())
        else:
            dist = 1e9
        r["hand_px"] = dist
        r["occ"] = float(((seg == HAND_ID) & sil).sum() / max(sil.sum(), 1))
    return rows


def stats(sel: list[dict]) -> tuple[int, float, float, float]:
    A = np.array([x["human"]["e"] for x in sel]) * 1000
    B = np.array([x["robot"]["e"] for x in sel]) * 1000
    na = np.linalg.norm(A, axis=1)
    nb = np.linalg.norm(B, axis=1)
    nd = np.linalg.norm(A - B, axis=1)
    f = 1.0 - float(np.mean(nd ** 2)) / float(np.mean(na ** 2) + np.mean(nb ** 2))
    return len(sel), float(na.mean()), float(nd.mean()), f


def main() -> None:
    src = sys.argv[1] if len(sys.argv) > 1 else "../data/out/loop_appearance.json"
    rows = annotate(json.loads(Path(src).read_text()))
    print(f"{len(rows)} paired fits, split by how close the hand came to the object\n")
    print(f"{'group':34} {'n':>4} {'error':>9} {'differenced':>13} {'shared f':>10}")
    print("-" * 74)
    for name, pred in GROUPS:
        sel = [r for r in rows if pred(r)]
        if len(sel) < 4:
            print(f"{name:34} {len(sel):4d}   (too few)")
            continue
        n, e, dd, f = stats(sel)
        print(f"{name:34} {n:4d} {e:7.1f}mm {dd:11.1f}mm {f:+10.2f}")
    print("\nThe rows that matter are the ones where the pixels actually changed. If the shared")
    print("fraction holds up there, the bias is a property of the scene geometry and the loop")
    print("survives the embodiment swap; if it only holds where the hand was far away, the figure")
    print("was measuring two identical images.")


if __name__ == "__main__":
    main()
