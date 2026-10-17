"""
Camera-space view of the reconstructed hands -- corrected meshes only.

viz3d_video.py draws the raw WiLoR prediction beside the crop-corrected one, to
show what the correction does. That comparison is the wrong thing for a demo
reel: two overlapping hands read as a glitch. This draws only the corrected
mesh, which is the one every downstream stage actually uses.

The correction itself: WiLoR regresses a hand in the frame of its own square
crop, so a hand away from the optical axis comes back rotated by the angle
between the crop ray and the view axis. crop_correction rotates it back.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import crop_correction as cc

BG = [0.02, 0.02, 0.025, 1.0]
COL = {"left": [0.92, 0.92, 0.92], "right": [0.62, 0.86, 0.26]}


def grid(o3d, centre, n=16, step=0.04):
    pts, lines = [], []
    s = n * step / 2
    cx, cy, cz = centre
    for i in range(n + 1):
        t = -s + i * step
        pts += [[cx - s, cy, cz + t], [cx + s, cy, cz + t],
                [cx + t, cy, cz - s], [cx + t, cy, cz + s]]
        lines += [[len(pts) - 4, len(pts) - 3], [len(pts) - 2, len(pts) - 1]]
    g = o3d.geometry.LineSet()
    g.points = o3d.utility.Vector3dVector(np.array(pts))
    g.lines = o3d.utility.Vector2iVector(np.array(lines))
    g.colors = o3d.utility.Vector3dVector(np.tile([0.16, 0.16, 0.18], (len(lines), 1)))
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib", default="../data/own/calib_landscape_flat.json")
    ap.add_argument("--size", type=int, nargs=2, default=[1000, 620])
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--dist", type=float, default=5.0,
                    help="camera distance in hand-widths")
    a = ap.parse_args()

    import open3d as o3d
    from open3d.visualization import rendering

    z = np.load(a.pose)
    n = int(z["n"])
    faces = z["faces"]
    K = np.array(json.loads(Path(a.calib).read_text())["K"], float) * float(z["scale"])
    K[2, 2] = 1.0
    fps = a.fps or float(z["fps"])

    W, H = a.size
    ren = rendering.OffscreenRenderer(W, H)
    ren.scene.set_background(BG)
    ren.scene.scene.set_sun_light([-0.3, -0.9, -0.4], [1, 1, 1], 75000)
    ren.scene.scene.enable_sun_light(True)
    mat = rendering.MaterialRecord()
    mat.shader = "defaultLit"
    mat.base_roughness = 0.65

    allv = [z[k] for k in z.files if k.endswith("_v")]
    if not allv:
        raise SystemExit("no hands in this pose cache")
    # Frame on the HAND, not on the motion envelope. Sizing the camera distance
    # from the extent of the whole trajectory put it metres back and rendered
    # the hands as a single pixel.
    HAND = 0.09                      # MANO half-extent, metres
    dist = a.dist * HAND

    # Track the hands so they stay centred, but smooth it: snapping the camera
    # to the per-frame centroid makes the background swim.
    cen = {}
    for i in range(n):
        vs = [z[f"{i:04d}_{s_}_v"] for s_ in ("left", "right")
              if f"{i:04d}_{s_}_v" in z.files]
        if vs:
            cen[i] = np.concatenate(vs, 0).mean(0)
    keys = sorted(cen)
    smooth = {}
    for i in keys:
        w = [cen[j] for j in keys if abs(j - i) <= 6]
        smooth[i] = np.mean(w, axis=0)
    fallback = np.mean(list(cen.values()), axis=0) if cen else np.zeros(3)

    frames, drawn = [], 0
    for i in range(n):
        centre = smooth.get(i, fallback)
        for nm in ("grid", "left", "right"):
            if ren.scene.has_geometry(nm):
                ren.scene.remove_geometry(nm)
        ren.scene.add_geometry("grid", grid(o3d, [centre[0], centre[1] + 0.10, centre[2]]), mat)
        any_hand = False
        for side in ("left", "right"):
            kv, kj, kb = f"{i:04d}_{side}_v", f"{i:04d}_{side}_j", f"{i:04d}_{side}_b"
            if kv not in z.files:
                continue
            V, J, box = z[kv].astype(np.float64), z[kj].astype(np.float64), z[kb]
            uvc = np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0])
            R = cc.correction(uvc, K)
            c = J.mean(0)
            V = (V - c) @ R.T + c          # same rotation, same centre, as the joints
            m = o3d.geometry.TriangleMesh()
            m.vertices = o3d.utility.Vector3dVector(V)
            m.triangles = o3d.utility.Vector3iVector(faces)
            m.compute_vertex_normals()
            m.paint_uniform_color(COL[side])
            ren.scene.add_geometry(side, m, mat)
            any_hand = True
        drawn += any_hand
        eye = centre + np.array([0.0, -0.45 * dist, -dist])
        ren.scene.camera.look_at(centre.tolist(), eye.tolist(), [0, -1, 0])
        img = cv2.cvtColor(np.asarray(ren.render_to_image()), cv2.COLOR_RGB2BGR)
        cv2.putText(img, f"corrected MANO - camera frame   f{i:04d}", (18, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (210, 210, 210), 1, cv2.LINE_AA)
        cv2.circle(img, (22, H - 26), 7, (235, 235, 235), -1)
        cv2.putText(img, "left", (38, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200, 200, 200), 1, cv2.LINE_AA)
        cv2.circle(img, (104, H - 26), 7, (66, 219, 158), -1)
        cv2.putText(img, "right", (120, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200, 200, 200), 1, cv2.LINE_AA)
        frames.append(img)

    import imageio.v2 as iio
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    iio.mimsave(a.out, [f[:, :, ::-1] for f in frames], fps=fps, quality=9)
    print(f"wrote {a.out}: {len(frames)} frames, hands drawn on {drawn} "
          f"({100*drawn/max(n,1):.0f}%)")


if __name__ == "__main__":
    main()
