"""
Presentation renderer: RGB observation beside the camera-space reconstruction.

Two things this does differently from the earlier viz. The irrelevant parts of
the frame are DARKENED toward the page background rather than cropped away, so
the room still reads as a room and the panel keeps its rectangle -- a hard crop
looked like a mistake. And the dark is the theme's own background colour, not
black, so the fade has no visible edge against the panel.

Left/right hands are drawn in different colours because the newer takes are
two-handed and an undifferentiated pair of meshes is unreadable.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

BG = (14, 13, 11)            # BGR page background
PANEL = (26, 24, 21)
ACCENT = (112, 232, 159)     # green, right hand
LEFT_C = (235, 235, 235)     # white, left hand
RULE = (70, 66, 60)
FONT = cv2.FONT_HERSHEY_SIMPLEX

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
         (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)]


def vignette(shape, focus, strength=0.86, soft=0.33):
    """
    Soft elliptical keep-region around the action.

    `focus` is (cx, cy, rx, ry) in pixels. Everything outside fades toward the
    page background. This is deliberately not a segmentation: a hard object
    boundary draws the eye to the mask itself, while a wide soft falloff just
    reads as depth of field.
    """
    h, w = shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy, rx, ry = focus
    d = np.sqrt(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2)
    m = np.clip((1.0 + soft - d) / soft, 0.0, 1.0)
    return m * strength + (1.0 - strength)


def apply_fade(img, m):
    bg = np.empty_like(img, np.float32)
    bg[:] = BG
    f = img.astype(np.float32)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[:, :, None].astype(np.float32)
    dim = f * 0.35 + g * 0.25 + bg * 0.40
    m3 = m[:, :, None]
    return np.clip(f * m3 + dim * (1 - m3), 0, 255).astype(np.uint8)


def draw_skeleton(img, uv, colour, r=3):
    for a, b in BONES:
        cv2.line(img, tuple(uv[a]), tuple(uv[b]), colour, 2, cv2.LINE_AA)
    for p in uv:
        cv2.circle(img, tuple(p), r, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(p), r, colour, 1, cv2.LINE_AA)


def label(img, text, org, scale=0.5, colour=(225, 225, 225), weight=1):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), weight + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, colour, weight, cv2.LINE_AA)


def panel(w, h, title, idx):
    p = np.empty((h, w, 3), np.uint8)
    p[:] = PANEL
    cv2.rectangle(p, (0, 0), (w - 1, 44), BG, -1)
    label(p, idx, (16, 29), 0.52, ACCENT, 1)
    label(p, title, (16 + 34, 29), 0.52, (235, 235, 235), 1)
    cv2.line(p, (0, 45), (w, 45), RULE, 1)
    return p


def build_renderer(w, h):
    import open3d as o3d
    from open3d.visualization import rendering
    ren = rendering.OffscreenRenderer(w, h)
    ren.scene.set_background([BG[2] / 255, BG[1] / 255, BG[0] / 255, 1.0])
    ren.scene.scene.set_sun_light([-0.3, -0.9, -0.4], [1, 1, 1], 60000)
    ren.scene.scene.enable_sun_light(True)
    return ren, o3d, rendering


def grid(o3d, n=12, step=0.05, y=0.0, z0=0.0):
    pts, lines = [], []
    s = n * step / 2
    for i in range(n + 1):
        t = -s + i * step
        pts += [[-s, y, z0 + t + s], [s, y, z0 + t + s],
                [t, y, z0], [t, y, z0 + n * step]]
        lines += [[len(pts) - 4, len(pts) - 3], [len(pts) - 2, len(pts) - 1]]
    g = o3d.geometry.LineSet()
    g.points = o3d.utility.Vector3dVector(np.array(pts))
    g.lines = o3d.utility.Vector2iVector(np.array(lines))
    g.colors = o3d.utility.Vector3dVector(np.tile([0.22, 0.21, 0.19], (len(lines), 1)))
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib", default="../data/own/calib_landscape_flat.json")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--panel", type=int, nargs=2, default=[760, 560])
    a = ap.parse_args()

    import json
    z = np.load(a.pose)
    n = int(z["n"])
    faces = z["faces"]
    scale = float(z["scale"])
    K = np.array(json.load(open(a.calib))["K"], float) * scale
    K[2, 2] = 1.0

    rot = int(z["rotation"])
    code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rot)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(a.start * fps))

    PW, PH = a.panel
    ren, o3d, rendering = build_renderer(PW, PH - 70)
    mat = rendering.MaterialRecord()
    mat.shader = "defaultLit"

    frames = []
    kept, i = 0, 0
    while kept < n:
        ok, img = cap.read()
        if not ok:
            break
        if i % a.every:
            i += 1
            continue
        if code is not None:
            img = cv2.rotate(img, code)
        img = cv2.resize(img, None, fx=scale, fy=scale)
        H, W = img.shape[:2]

        hands = {}
        for side in ("right", "left"):
            k = f"{kept:04d}_{side}_v"
            if k in z.files:
                hands[side] = (z[k], z[f"{kept:04d}_{side}_j"])

        # ---- left panel: observation, faded outside the action -------------
        if hands:
            allj = np.concatenate([j for _, j in hands.values()])
            uvs = (allj[:, :2] / allj[:, 2:3]) @ K[:2, :2].T + K[:2, 2]
            cx, cy = uvs[:, 0].mean(), uvs[:, 1].mean()
            rx = max(uvs[:, 0].ptp(), W * 0.18) * 1.9
            ry = max(uvs[:, 1].ptp(), H * 0.18) * 1.9
        else:
            cx, cy, rx, ry = W / 2, H / 2, W * 0.42, H * 0.42
        obs = apply_fade(img, vignette(img.shape, (cx, cy, rx, ry)))
        for side, (v, j) in hands.items():
            uv = ((j[:, :2] / j[:, 2:3]) @ K[:2, :2].T + K[:2, 2]).astype(int)
            draw_skeleton(obs, uv, ACCENT if side == "right" else LEFT_C)
        obs = cv2.resize(obs, (PW, PH - 70))

        # ---- right panel: camera-space reconstruction -----------------------
        for name in list(ren.scene.scene.get_geometries() if hasattr(ren.scene.scene, "get_geometries") else []):
            ren.scene.remove_geometry(name)
        for nm in ("grid", "right", "left"):
            if ren.scene.has_geometry(nm):
                ren.scene.remove_geometry(nm)
        centre = np.zeros(3)
        if hands:
            centre = np.mean([v.mean(0) for v, _ in hands.values()], axis=0)
        ren.scene.add_geometry("grid", grid(o3d, z0=float(centre[2]) - 0.15), mat)
        for side, (v, j) in hands.items():
            m = o3d.geometry.TriangleMesh()
            m.vertices = o3d.utility.Vector3dVector(v.astype(np.float64))
            m.triangles = o3d.utility.Vector3iVector(faces)
            m.compute_vertex_normals()
            c = (ACCENT if side == "right" else LEFT_C)
            m.paint_uniform_color([c[2] / 255, c[1] / 255, c[0] / 255])
            ren.scene.add_geometry(side, m, mat)
        eye = centre + np.array([0.0, -0.22, -0.42])
        ren.scene.camera.look_at(centre.tolist(), eye.tolist(), [0, -1, 0])
        rec = cv2.cvtColor(np.asarray(ren.render_to_image()), cv2.COLOR_RGB2BGR)

        # ---- compose --------------------------------------------------------
        L = panel(PW, PH, "RGB OBSERVATION", "01 /")
        R = panel(PW, PH, "CAMERA-SPACE RECONSTRUCTION", "02 /")
        L[46:46 + obs.shape[0], :] = obs
        R[46:46 + rec.shape[0], :] = rec
        for p, foot in ((L, f"t = {kept*a.every/fps:5.2f}s"),
                        (R, "left" if "left" in hands else "")):
            cv2.line(p, (0, PH - 34), (PW, PH - 34), RULE, 1)
        label(L, f"t = {kept * a.every / fps:5.2f} s", (16, PH - 12), 0.46, (190, 190, 190))
        label(L, f"{W}x{H} - monocular RGB", (PW - 250, PH - 12), 0.42, (140, 140, 140))
        seen = " ".join(s.upper() for s in ("left", "right") if s in hands) or "NO HAND"
        label(R, seen, (16, PH - 12), 0.46, ACCENT if "right" in hands else (190, 190, 190))
        label(R, "MANO - camera frame, metric", (PW - 280, PH - 12), 0.42, (140, 140, 140))

        gap = np.empty((PH, 12, 3), np.uint8)
        gap[:] = BG
        frames.append(np.hstack([L, gap, R]))
        kept += 1
        i += 1

    import imageio.v2 as iio
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    iio.mimsave(a.out, [f[:, :, ::-1] for f in frames], fps=fps / a.every, quality=9)
    print(f"wrote {a.out}: {len(frames)} frames at {fps/a.every:.0f} fps")


if __name__ == "__main__":
    main()
