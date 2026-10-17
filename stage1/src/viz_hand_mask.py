"""Render WiLoR's reconstructed hand: mesh, silhouette mask, and depth, over the real image.

WiLoR does not output a mask. It outputs a MANO mesh, 778 vertices and 1538 faces, which is
strictly more information: projecting it gives the silhouette, and rasterising its depth shows
which part of the hand is nearest the camera. Seeing the mesh rather than a skeleton is also the
clearest way to judge what the model believes about the parts of the hand it cannot see, since
MANO always returns a complete hand whether or not the fingers were visible.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def project(verts: np.ndarray, K: np.ndarray) -> np.ndarray:
    uv = (K @ verts.T).T
    return uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6)


def rasterise(verts_cam: np.ndarray, faces: np.ndarray, K: np.ndarray,
              shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Painter's-algorithm rasterisation: returns (mask, depth).

    Faces are drawn back to front so nearer triangles overwrite farther ones, which is enough
    for a silhouette and a depth map without pulling in a GL rasteriser.
    """
    h, w = shape
    mask = np.zeros((h, w), np.uint8)
    depth = np.full((h, w), np.inf, np.float32)
    uv = project(verts_cam, K)
    order = np.argsort(-verts_cam[faces].mean(axis=1)[:, 2])    # far to near
    for f in faces[order]:
        tri = uv[f].astype(np.int32)
        z = float(verts_cam[f][:, 2].mean())
        cv2.fillConvexPoly(mask, tri, 255)
        cv2.fillConvexPoly(depth, tri, z)
    return mask, depth


def colourise_depth(depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    d = depth.copy()
    finite = np.isfinite(d) & (mask > 0)
    if not finite.any():
        return np.zeros((*depth.shape, 3), np.uint8)
    lo, hi = np.percentile(d[finite], [2, 98])
    norm = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    out = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    out[~finite] = 0
    return out


def main(seq: str, cam: str, side: str, n: int, stride: int, out: Path) -> None:
    import yaml

    from multiview import ROOT
    from wilor_full import WiLoRFull

    c = yaml.safe_load(open(ROOT / "calibration" / "intrinsics" / f"{cam}.yaml"))["color"]
    K = np.array([[c["fx"], 0, c["ppx"]], [0, c["fy"], c["ppy"]], [0, 0, 1]], np.float64)
    d = ROOT / "subject_1" / seq / cam

    import hand_backends as hb
    from pnp_pose import solve_hand_pose
    det = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer=side)
    wf = WiLoRFull()
    faces = wf.model.mano.faces if hasattr(wf.model.mano, "faces") else None
    if faces is None:
        import numpy as _np
        faces = _np.asarray(wf.model.mano.faces_tensor.cpu().numpy())
    faces = np.asarray(faces, np.int32)

    rows = []
    for ip in sorted(d.glob("color_*.jpg"))[::stride][:n]:
        img = cv2.imread(str(ip))
        if img is None:
            continue
        hf = det(img)
        r = wf(img, is_right=(side == "right"))
        if r is None or not hf.ok:
            continue
        # Place the mesh by PnP, not by the network's weak-perspective camera. That camera head
        # is the component we already replaced for the joints: it put the hand tens of metres
        # away, which projects the whole mesh to a single pixel.
        J = r["joints_rel"].astype(np.float64)
        V = r["vertices"].astype(np.float64)
        V = V - V.mean(0) + J.mean(0)                 # vertices into the joints' frame
        sol = solve_hand_pose(J, hf.uv, K.astype(np.float32), None)
        if sol is None:
            continue
        R, t, _ = sol
        V = (V @ R.T) + t

        mask, depth = rasterise(V, faces, K, img.shape[:2])
        overlay = img.copy()
        overlay[mask > 0] = (0.45 * overlay[mask > 0] +
                             0.55 * np.array([60, 190, 90])).astype(np.uint8)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, cnts, -1, (255, 255, 255), 2)
        dep = colourise_depth(depth, mask)

        tiles = []
        for im, lab in ((img, "input"), (overlay, "MANO mesh overlay"),
                        (cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), "silhouette mask"),
                        (dep, "mesh depth")):
            t = im.copy()
            bar = np.full((30, t.shape[1], 3), 22, np.uint8)
            cv2.putText(bar, lab, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1,
                        cv2.LINE_AA)
            tiles.append(np.vstack([bar, t]))
        rows.append(np.hstack(tiles))

    if not rows:
        print("nothing rendered")
        return
    grid = np.vstack(rows)
    head = np.full((40, grid.shape[1], 3), 22, np.uint8)
    cv2.putText(head, "WiLoR reconstructs a complete MANO hand: 778 vertices, 1538 faces. "
                      "The mask is the projected mesh, not a segmentation.",
                (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.imwrite(str(out), np.vstack([head, grid]))
    print(f"wrote {out}  ({len(rows)} frames)")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seq", default="20231025_170231")
    a.add_argument("--cam", default="105322251564")
    a.add_argument("--hand", default="right")
    a.add_argument("--n", type=int, default=4)
    a.add_argument("--stride", type=int, default=90)
    a.add_argument("--out", default="../../experiments/09_phantom_embodiment_swap/figures/10_hand_mask.png")
    args = a.parse_args()
    main(args.seq, args.cam, args.hand, args.n, args.stride, Path(args.out))
