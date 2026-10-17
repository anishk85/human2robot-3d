"""Sanity-check HO-Cap's object poses before trusting any error measured against them.

A 155 degree rotation error with a 4 mm ICP residual means the fit matched the visible surface but
reported it in some other frame, so the first thing to establish is what frame `obj_poses` is in.
Projecting the mesh under the ground-truth pose answers it directly: if the silhouette lands on the
segmentation mask, the pose is in this camera's frame and the estimator is at fault; if it lands
somewhere else, the pose is in a master or world frame and every number measured against it is
meaningless.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import trimesh
import yaml

from multiview import ROOT

MODELS = ROOT / "models_tmp" / "models"
SEQ, CAM = "20231025_170231", "105322251564"


def main() -> None:
    c = yaml.safe_load(open(ROOT / "calibration" / "intrinsics" / f"{CAM}.yaml"))["color"]
    K = np.array([[c["fx"], 0, c["ppx"]], [0, c["fy"], c["ppy"]], [0, 0, 1]], float)
    d = ROOT / "subject_1" / SEQ / CAM

    tiles = []
    for idx in ("000300", "000450", "000600"):
        z = np.load(d / f"label_{idx}.npz", allow_pickle=True)
        img = cv2.imread(str(d / f"color_{idx}.jpg"))
        seg = z["seg_mask"]
        names = [str(s) for s in z["obj_class_names"]]

        vis = img.copy()
        # the mask HO-Cap gives, one colour per object
        overlay = np.zeros_like(img)
        for oi in range(1, 5):
            overlay[seg == oi] = [(0, 180, 255), (255, 120, 0), (0, 255, 120), (200, 0, 200)][oi - 1]
        vis = cv2.addWeighted(vis, 0.65, overlay, 0.35, 0)

        report = []
        for oi, name in enumerate(names):
            if not name.startswith("G") or not (MODELS / name).exists():
                continue
            m = trimesh.load(MODELS / name / "cleaned_mesh_2000.obj", process=False, force="mesh")
            v = np.asarray(m.vertices, float)
            T = z["obj_poses"][oi]
            if not np.isfinite(T).all():
                continue
            P = v @ T[:3, :3].T + T[:3, 3]
            front = P[:, 2] > 1e-3
            uv = (P[front] @ K.T)
            uv = (uv[:, :2] / uv[:, 2:3]).astype(int)
            ok = (uv[:, 0] >= 0) & (uv[:, 0] < img.shape[1]) & \
                 (uv[:, 1] >= 0) & (uv[:, 1] < img.shape[0])
            for u, vv in uv[ok]:
                cv2.circle(vis, (u, vv), 1, (255, 255, 255), -1)
            # how much of the projected mesh lands on this object's mask
            if ok.sum():
                hit = float(np.mean(seg[uv[ok][:, 1], uv[ok][:, 0]] == (oi + 1)))
                report.append(f"{name} {100*hit:.0f}%")
        label = f"{idx}  mesh-on-mask: " + ", ".join(report)
        bar = np.full((28, img.shape[1], 3), 20, np.uint8)
        cv2.putText(bar, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1,
                    cv2.LINE_AA)
        tiles.append(np.vstack([bar, vis]))
        print(label)

    out = Path("../../experiments/07_object_6d_tabletop_fit/figures/15_obj_gt_check.png")
    cv2.imwrite(str(out), np.hstack(tiles))
    print(f"wrote {out}")
    print("white dots are the mesh under the ground-truth pose; the tint is HO-Cap's mask")


if __name__ == "__main__":
    main()
