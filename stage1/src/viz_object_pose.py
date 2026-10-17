"""Fitted object poses drawn against ground truth, to check that ADD-S is not flattering them.

ADD-S measures nearest-point distance, so it forgives any rotation the object's own symmetry makes
unobservable. That is the right metric for these objects, but it is permissive by construction, and
the only way to be sure it is not hiding a bad fit is to look: the fitted silhouette and the
ground-truth silhouette should cover the same pixels, whatever rotation each reports.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
import yaml
from scipy.spatial import cKDTree

from multiview import ROOT
from object_fit import silhouette

MODELS = ROOT / "models_tmp" / "models"
SEQ, CAM = "20231025_170231", "105322251564"
TAG = "da3_rescaled_tabletop"


def main() -> None:
    c = yaml.safe_load(open(ROOT / "calibration" / "intrinsics" / f"{CAM}.yaml"))["color"]
    K = np.array([[c["fx"], 0, c["ppx"]], [0, c["fy"], c["ppy"]], [0, 0, 1]], float)
    d = ROOT / "subject_1" / SEQ / CAM
    rows = [r for r in json.loads(Path("../data/out/object_pose.json").read_text()) if TAG in r]
    meshes = {}

    frames = sorted({r["frame"] for r in rows})
    picks = [frames[i] for i in np.linspace(0, len(frames) - 1, 3).astype(int)]
    tiles = []
    for fr in picks:
        img = cv2.imread(str(d / f"color_{fr}.jpg"))
        if img is None:
            continue
        vis = img.copy()
        txt = []
        for r in [x for x in rows if x["frame"] == fr]:
            name = r["obj"]
            if name not in meshes:
                meshes[name] = np.asarray(trimesh.load(
                    MODELS / name / "cleaned_mesh_2000.obj", process=False,
                    force="mesh").vertices, float)
            m = meshes[name]
            e = r[TAG]
            Rf, tf = np.array(e["R"]), np.array(e["t"])
            Rg, tg = np.array(e["Rg"]), np.array(e["tg"])
            sg = silhouette(m, Rg, tg, K, img.shape[:2])
            sf = silhouette(m, Rf, tf, K, img.shape[:2])
            vis[sg] = (0.45 * vis[sg] + 0.55 * np.array([60, 220, 60])).astype(np.uint8)
            cnt, _ = cv2.findContours(sf.astype(np.uint8), cv2.RETR_EXTERNAL,
                                      cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnt, -1, (40, 120, 255), 2)
            adds = cKDTree(m @ Rg.T + tg).query(m @ Rf.T + tf, k=1)[0].mean() * 1000
            txt.append(f"{name} {adds:.0f}mm")
        bar = np.full((52, img.shape[1], 3), 20, np.uint8)
        cv2.putText(bar, f"frame {fr}", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(bar, "ADD-S:  " + "   ".join(txt), (6, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.44,
                    (190, 220, 190), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, vis]))

    grid = np.hstack(tiles)
    head = np.full((44, grid.shape[1], 3), 20, np.uint8)
    cv2.putText(head, "Object 6D pose from monocular DA3 depth.  green fill = ground truth,"
                      "  orange outline = our fit", (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (240, 240, 240), 1, cv2.LINE_AA)
    out = Path("../../experiments/07_object_6d_tabletop_fit/figures/16_object_pose.png")
    cv2.imwrite(str(out), np.vstack([head, grid]))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
