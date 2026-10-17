"""
The demonstration figure: what the camera saw, and what we recovered from it.

  01  RGB OBSERVATION            the clip, hand skeletons drawn on it, the room
                                 around the work surface hidden
  02  CAMERA-SPACE RECONSTRUCTION the crop-corrected MANO hands, in metres, in
                                 the camera's own frame

Rendered in ONE pass from one pose cache so the two panels cannot drift apart;
composing two separately-rendered videos is how a demo ends up a frame or two
out of step, which is exactly the thing a viewer notices.

The right panel is what makes the claim legible: the left panel alone could be
any hand tracker drawing lines on pixels, while the right shows the hands
standing in a metric 3D space, which is the thing a robot can actually be
retargeted to.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import crop_correction as cc

BG = (10, 10, 12)
PANEL_BG = (18, 18, 21)
RULE = (62, 60, 56)
ACCENT = (112, 232, 159)
HAND2D = {"right": (60, 220, 60), "left": (235, 200, 90)}
HAND3D = {"left": [0.92, 0.92, 0.92], "right": [0.62, 0.86, 0.26]}
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
         (0, 17), (17, 18), (18, 19), (19, 20)]
ARUCO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
SCENE_IDS, OBJ_IDS = {0, 1}, set(range(10, 16))
F = cv2.FONT_HERSHEY_SIMPLEX


def label(img, text, org, sc=0.5, col=(226, 226, 226), w=1):
    cv2.putText(img, text, org, F, sc, (0, 0, 0), w + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, F, sc, col, w, cv2.LINE_AA)


def chrome(w, h, num, title):
    p = np.empty((h, w, 3), np.uint8)
    p[:] = PANEL_BG
    cv2.rectangle(p, (0, 0), (w, 42), BG, -1)
    label(p, num, (16, 28), 0.5, ACCENT)
    label(p, title, (54, 28), 0.5)
    cv2.line(p, (0, 43), (w, 43), RULE, 1)
    cv2.line(p, (0, h - 34), (w, h - 34), RULE, 1)
    return p


def fit(img, w, h):
    s = min(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
    out = np.empty((h, w, 3), np.uint8)
    out[:] = PANEL_BG
    y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def hide_outside(img, m, dark=(16, 16, 16)):
    a = m[:, :, None]
    fill = np.empty_like(img, np.float32)
    fill[:] = dark
    return np.clip(img.astype(np.float32) * a + fill * (1 - a), 0, 255).astype(np.uint8)


def static_region(shape, pts, pad=0.14, feather=0.02):
    h, w = shape[:2]
    m = np.zeros((h, w), np.float32)
    if len(pts) < 3:
        m[int(0.08 * h):int(0.97 * h), int(0.04 * w):int(0.96 * w)] = 1.0
    else:
        cv2.fillConvexPoly(m, cv2.convexHull(np.array(pts, np.float32)).astype(np.int32), 1.0)
        k = int(max(h, w) * pad) | 1
        m = cv2.dilate(m, np.ones((k, k), np.uint8))
    k = int(max(h, w) * feather) | 1
    return cv2.GaussianBlur(m, (k, k), 0)


def grid(o3d, c, n=14, step=0.03):
    pts, lines = [], []
    s = n * step / 2
    for i in range(n + 1):
        t = -s + i * step
        pts += [[c[0] - s, c[1], c[2] + t], [c[0] + s, c[1], c[2] + t],
                [c[0] + t, c[1], c[2] - s], [c[0] + t, c[1], c[2] + s]]
        lines += [[len(pts) - 4, len(pts) - 3], [len(pts) - 2, len(pts) - 1]]
    g = o3d.geometry.LineSet()
    g.points = o3d.utility.Vector3dVector(np.array(pts))
    g.lines = o3d.utility.Vector2iVector(np.array(lines))
    g.colors = o3d.utility.Vector3dVector(np.tile([0.17, 0.17, 0.19], (len(lines), 1)))
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib", default="../data/own/calib_landscape_flat.json")
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--panel", type=int, nargs=2, default=[840, 620])
    ap.add_argument("--dist", type=float, default=4.2)
    ap.add_argument("--title", default=None)
    a = ap.parse_args()

    import open3d as o3d
    from open3d.visualization import rendering

    z = np.load(a.pose)
    n = int(z["n"])
    faces = z["faces"]
    scale = float(z["scale"])
    K = np.array(json.loads(Path(a.calib).read_text())["K"], float) * scale
    K[2, 2] = 1.0
    dist = np.zeros(5)
    rot = int(z["rotation"])
    code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rot)

    def frames():
        cap = cv2.VideoCapture(a.video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(a.start * fps))
        i = k = 0
        while k < n:
            ok, img = cap.read()
            if not ok:
                break
            if i % a.every == 0:
                if code is not None:
                    img = cv2.rotate(img, code)
                yield k, a.start + k * a.every / fps, cv2.resize(img, None, fx=scale, fy=scale)
                k += 1
            i += 1
        cap.release()

    fps_out = (cv2.VideoCapture(a.video).get(cv2.CAP_PROP_FPS) or 30.0) / a.every

    # pass 1: the region worth showing, fixed for the clip
    anchors, tagcache, shape = [], {}, None
    adet = cv2.aruco.ArucoDetector(ARUCO, cv2.aruco.DetectorParameters())
    for k, t, img in frames():
        shape = img.shape
        cs, ids, _ = adet.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        tg = []
        if ids is not None:
            for c, ii in zip(cs, ids.flatten()):
                ii = int(ii)
                if ii not in SCENE_IDS | OBJ_IDS:
                    continue
                q = c.reshape(4, 2).astype(np.float32)
                tg.append((ii, q))
                anchors.extend(q.tolist())
        tagcache[k] = tg
        for side in ("left", "right"):
            kj = f"{k:04d}_{side}_j"
            if kj in z.files:
                J = z[kj]
                uv = (J[:, :2] / J[:, 2:3]) @ K[:2, :2].T + K[:2, 2]
                anchors.extend(uv.tolist())
    region = static_region(shape, anchors)
    print(f"pass 1: {n} frames, keep region {100*(region > 0.5).mean():.0f}%", flush=True)

    PW, PH = a.panel
    ren = rendering.OffscreenRenderer(PW, PH - 76)
    ren.scene.set_background([BG[2] / 255, BG[1] / 255, BG[0] / 255, 1.0])
    ren.scene.scene.set_sun_light([-0.3, -0.9, -0.4], [1, 1, 1], 75000)
    ren.scene.scene.enable_sun_light(True)
    mat = rendering.MaterialRecord()
    mat.shader = "defaultLit"
    mat.base_roughness = 0.6

    cen = {}
    for i in range(n):
        vs = [z[f"{i:04d}_{s}_v"] for s in ("left", "right") if f"{i:04d}_{s}_v" in z.files]
        if vs:
            cen[i] = np.concatenate(vs, 0).mean(0)
    keys = sorted(cen)
    smooth = {i: np.mean([cen[j] for j in keys if abs(j - i) <= 6], axis=0) for i in keys}
    fallback = np.mean(list(cen.values()), axis=0) if cen else np.zeros(3)
    camdist = a.dist * 0.09

    title = a.title or Path(a.video).stem
    out = []
    for k, t, img in frames():
        # ---- 01 observation
        obs = hide_outside(img, region)
        for ii, q in tagcache.get(k, []):
            col = (0, 220, 255) if ii in SCENE_IDS else (255, 180, 60)
            cv2.polylines(obs, [q.astype(int)], True, col, 2, cv2.LINE_AA)
        depth = None
        for side in ("left", "right"):
            kj = f"{k:04d}_{side}_j"
            if kj not in z.files:
                continue
            J = z[kj]
            uv = ((J[:, :2] / J[:, 2:3]) @ K[:2, :2].T + K[:2, 2]).astype(int)
            c = HAND2D[side]
            for x, y in BONES:
                cv2.line(obs, tuple(uv[x]), tuple(uv[y]), c, 2, cv2.LINE_AA)
            for u, v in uv:
                cv2.circle(obs, (u, v), 4, (255, 255, 255), -1, cv2.LINE_AA)
            depth = float(J[:, 2].mean())

        # ---- 02 reconstruction
        centre = smooth.get(k, fallback)
        for nm in ("grid", "left", "right"):
            if ren.scene.has_geometry(nm):
                ren.scene.remove_geometry(nm)
        ren.scene.add_geometry("grid", grid(o3d, [centre[0], centre[1] + 0.11, centre[2]]), mat)
        seen = []
        for side in ("left", "right"):
            kv = f"{k:04d}_{side}_v"
            if kv not in z.files:
                continue
            V = z[kv].astype(np.float64)
            m = o3d.geometry.TriangleMesh()
            m.vertices = o3d.utility.Vector3dVector(V)
            m.triangles = o3d.utility.Vector3iVector(faces)
            m.compute_vertex_normals()
            m.paint_uniform_color(HAND3D[side])
            ren.scene.add_geometry(side, m, mat)
            seen.append(side)
        eye = centre + np.array([0.0, -0.45 * camdist, -camdist])
        ren.scene.camera.look_at(centre.tolist(), eye.tolist(), [0, -1, 0])
        rec = cv2.cvtColor(np.asarray(ren.render_to_image()), cv2.COLOR_RGB2BGR)

        L = chrome(PW, PH, "01 /", "RGB OBSERVATION")
        R = chrome(PW, PH, "02 /", "CAMERA-SPACE RECONSTRUCTION")
        L[44:PH - 35] = fit(obs, PW, PH - 79)
        R[44:PH - 35] = fit(rec, PW, PH - 79)
        label(L, f"t = {t:5.2f} s", (16, PH - 12), 0.46, (195, 195, 195))
        label(L, "monocular RGB - single camera", (PW - 290, PH - 12), 0.42, (140, 140, 140))
        hands = "+".join(seen) if seen else "no hand"
        label(R, hands, (16, PH - 12), 0.46, ACCENT if seen else (170, 170, 170))
        if depth is not None:
            label(R, f"hand depth {depth*100:.0f} cm", (PW - 250, PH - 12), 0.42, (140, 140, 140))

        gap = np.empty((PH, 10, 3), np.uint8)
        gap[:] = BG
        row = np.hstack([L, gap, R])
        head = np.empty((42, row.shape[1], 3), np.uint8)
        head[:] = BG
        label(head, title, (16, 27), 0.56, (235, 235, 235))
        label(head, "hand-to-robot transfer  -  reconstruction from one RGB video",
              (row.shape[1] - 520, 27), 0.46, (150, 150, 150))
        out.append(np.vstack([head, row]))

    import imageio.v2 as iio
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    iio.mimsave(a.out, [f[:, :, ::-1] for f in out], fps=fps_out, quality=9)
    print(f"wrote {a.out}: {len(out)} frames at {fps_out:.0f} fps")


if __name__ == "__main__":
    main()
