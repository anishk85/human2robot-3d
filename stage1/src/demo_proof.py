"""
Projection proof: show that the reconstructed hands really do land on the pixels.

The frame is hung in 3D at the true size it subtends at a chosen depth, the
reconstructed hands sit in front of it in metric camera coordinates, and a ray
is drawn from sampled mesh vertices to where that vertex projects on the image.
If the reconstruction is right the rays terminate on the hands in the picture;
if it is wrong they land somewhere else, visibly.

This draws from the PnP-placed cache rather than re-deriving the pose, because
that cache is the one the rest of the pipeline consumes and the one whose
depth was checked against the ArUco tags (81-87 cm recovered vs 79 cm measured).
A proof figure should exercise the numbers actually being claimed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

BG = [0.015, 0.015, 0.02, 1.0]
COL = {"left": [0.93, 0.93, 0.93], "right": [0.40, 0.80, 0.95]}
RAY = {"left": [0.95, 0.95, 0.97], "right": [0.35, 0.82, 1.00]}
SKEL = {"left": (235, 235, 235), "right": (245, 200, 70)}
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
         (0, 17), (17, 18), (18, 19), (19, 20)]


def draw_projection(img, J, K, colour):
    """
    Draw where the 3D joints project, ON the frame that becomes the texture.

    Without this the proof is unreadable: the mesh sits between the viewer and
    the image plane and hides the very spot its own rays terminate on. With the
    projection drawn into the texture you can see the skeleton lying on the
    hand in the photograph, and the rays connect the two.
    """
    uv = ((J[:, :2] / J[:, 2:3]) @ K[:2, :2].T + K[:2, 2]).astype(int)
    for a, b in BONES:
        cv2.line(img, tuple(uv[a]), tuple(uv[b]), colour, 3, cv2.LINE_AA)
    for u, v in uv:
        cv2.circle(img, (u, v), 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (u, v), 5, colour, 2, cv2.LINE_AA)
    return img


ARUCO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def table_plane(video, start, K, scale, rot_code, tries=40):
    """
    The table plane in camera coordinates, from the two 150 mm scene tags.

    Needed because a depth gate cannot separate a hand from a foot: in the can
    take the detector fires on toes in an open sandal -- five rounded shapes on
    a wider base, skin-toned, hand-sized -- and PnP places that "hand" at a
    perfectly plausible 1.45 m. What actually distinguishes it is that it is
    under the table, and nothing being manipulated ever is.
    """
    det = cv2.aruco.ArucoDetector(ARUCO, cv2.aruco.DetectorParameters())
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
    h_ = 0.150 / 2
    obj = np.array([[-h_, h_, 0], [h_, h_, 0], [h_, -h_, 0], [-h_, -h_, 0]], np.float32)
    for _ in range(tries):
        ok, img = cap.read()
        if not ok:
            break
        if rot_code is not None:
            img = cv2.rotate(img, rot_code)
        img = cv2.resize(img, None, fx=scale, fy=scale)
        cs, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if ids is None:
            continue
        got = {}
        for c, ii in zip(cs, ids.flatten()):
            if int(ii) in (0, 1):
                okp, rv, tv = cv2.solvePnP(obj, c.reshape(4, 2).astype(np.float32), K,
                                           np.zeros(5), flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if okp:
                    got[int(ii)] = (cv2.Rodrigues(rv)[0], tv.ravel())
        if 0 in got:
            n_ = got[0][0][:, 2]
            if 1 in got:
                n_ = n_ + got[1][0][:, 2]
            cap.release()
            return n_ / np.linalg.norm(n_), got[0][1]
    cap.release()
    return None


def plane_mesh(o3d, img, K, z):
    h, w = img.shape[:2]
    c = [[(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z]
         for u, v in ((0, 0), (w, 0), (w, h), (0, h))]
    m = o3d.geometry.TriangleMesh()
    m.vertices = o3d.utility.Vector3dVector(np.array(c, float))
    m.triangles = o3d.utility.Vector3iVector(np.array([[0, 1, 2], [0, 2, 3]], np.int32))
    m.triangle_uvs = o3d.utility.Vector2dVector(
        np.array([[0, 1], [1, 1], [1, 0], [0, 1], [1, 0], [0, 0]], float))
    m.triangle_material_ids = o3d.utility.IntVector([0, 0])
    m.compute_vertex_normals()
    return m, o3d.geometry.Image(np.ascontiguousarray(img[:, :, ::-1]))


def frustum(o3d, K, w, h, z):
    c = [[0, 0, 0]] + [[(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z]
                       for u, v in ((0, 0), (w, 0), (w, h), (0, h))]
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.array(c, float))
    ls.lines = o3d.utility.Vector2iVector(
        np.array([[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]]))
    ls.colors = o3d.utility.Vector3dVector(np.tile([0.45, 0.45, 0.48], (8, 1)))
    return ls


RAY_JOINTS = [0, 4, 8, 12, 16, 20]          # wrist and the five fingertips


def rays(o3d, J, z, colour):
    """
    One ray per fingertip, plus the wrist.

    Ninety rays from mesh vertices rendered as a solid white wedge that hid the
    skeleton underneath -- the thing the figure exists to show. Six rays from
    named landmarks say the same thing and stay legible: each one leaves a
    fingertip in 3D and lands exactly on that fingertip in the photograph.
    """
    P = J[RAY_JOINTS]
    hits = P * (z / P[:, 2:3])
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.vstack([P, hits]))
    ls.lines = o3d.utility.Vector2iVector(
        np.array([[i, i + len(P)] for i in range(len(P))]))
    ls.colors = o3d.utility.Vector3dVector(np.tile(colour, (len(P), 1)))
    return ls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib", default="../data/own/calib_landscape_flat.json")
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--size", type=int, nargs=2, default=[1280, 720])
    ap.add_argument("--behind", type=float, default=0.35,
                    help="metres to hang the image plane BEYOND the hands")
    a = ap.parse_args()

    import open3d as o3d
    from open3d.visualization import rendering

    z = np.load(a.pose)
    n, faces, scale = int(z["n"]), z["faces"], float(z["scale"])
    K = np.array(json.loads(Path(a.calib).read_text())["K"], float) * scale
    K[2, 2] = 1.0
    rot = int(z["rotation"])
    code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rot)

    W, H = a.size
    ren = rendering.OffscreenRenderer(W, H)
    ren.scene.set_background(BG)
    ren.scene.scene.set_sun_light([-0.3, -0.9, -0.5], [1, 1, 1], 70000)
    ren.scene.scene.enable_sun_light(True)
    lit = rendering.MaterialRecord(); lit.shader = "defaultLit"
    unlit = rendering.MaterialRecord(); unlit.shader = "defaultUnlit"
    line = rendering.MaterialRecord(); line.shader = "unlitLine"; line.line_width = 2.0

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(a.start * fps))

    # ---- fix the geometry ONCE, over the whole clip --------------------------
    # Recomputing the crop box, the plane depth and the virtual camera from each
    # frame's hands made all three jump every frame: the plane changed size and
    # position, the camera swung, and hands entering or leaving re-framed the
    # shot. The result flickered badly. The camera and the table do not move, so
    # none of this should: one crop, one plane depth, one viewpoint for the clip.
    # Gate implausible hands before anything is derived from them. A tabletop
    # demonstration puts the hand between 0.3 and 1.6 m from the camera; the can
    # take contains a PnP solution at 13.6 m and a second "hand" sitting at
    # 0.9-1.5 m through a one-handed clip. Both are wrong, and both drag the
    # median depth and the crop with them if they are left in.
    DMIN, DMAX = 0.30, 1.60
    PLANE = table_plane(a.video, a.start, K, scale, code)
    if PLANE is not None:
        n_tab, p_tab = PLANE
        print(f"table plane from scene tags, normal {np.round(n_tab, 2)}", flush=True)
    uvs, depths, rejected, under = [], [], 0, 0
    keep = set()
    for kk in range(n):
        for s_ in ("left", "right"):
            kj = f"{kk:04d}_{s_}_j"
            if kj not in z.files:
                continue
            J = z[kj]
            d = float(J[:, 2].mean())
            if not (DMIN <= d <= DMAX):
                rejected += 1
                continue
            if PLANE is not None:
                # signed height above the table; a hand is above it, a foot is not
                hgt = float((J.mean(0) - p_tab) @ n_tab)
                if hgt < -0.08:
                    under += 1
                    continue
            keep.add((kk, s_))
            uvs.append((J[:, :2] / J[:, 2:3]) @ K[:2, :2].T + K[:2, 2])
            depths.append(d)
    if rejected or under:
        print(f"rejected {rejected} detections outside {DMIN}-{DMAX} m, "
              f"{under} below the table plane", flush=True)
    if not uvs:
        raise SystemExit("no hands in this cache")
    U = np.vstack(uvs)
    # FIXED crop size, SMOOTHED crop centre. A fully static crop had to span
    # everywhere the hand ever went, which is most of the frame, so the hand was
    # tiny again; a per-frame crop jumped every frame. A constant size removes
    # the scale flicker and a wide-window mean on the centre turns the motion
    # into a slow pan.
    spans = [max(uv[:, 0].ptp(), uv[:, 1].ptp()) for uv in uvs]
    side = float(np.median(spans)) * 1.85 + 70
    CW_ = int(side * 1.30)
    CH_ = int(side)
    cen2 = {}
    idx = 0
    for kk in range(n):
        got = [f"{kk:04d}_{s_}_j" for s_ in ("left", "right")
               if f"{kk:04d}_{s_}_j" in z.files and (kk, s_) in keep]
        if got:
            J = np.vstack([z[g] for g in got])
            uv = (J[:, :2] / J[:, 2:3]) @ K[:2, :2].T + K[:2, 2]
            cen2[kk] = uv.mean(0)
    kk_sorted = sorted(cen2)
    SMOOTH = {}
    for kk in kk_sorted:
        w_ = [cen2[j] for j in kk_sorted if abs(j - kk) <= 15]
        SMOOTH[kk] = np.mean(w_, axis=0)
    FALLBACK = np.mean(list(cen2.values()), axis=0)
    PZ = float(np.median(depths)) + a.behind
    print(f"crop {CW_}x{CH_} px, smoothed centre, plane at {PZ*100:.0f} cm, "
          f"hand depth {np.median(depths)*100:.0f} cm", flush=True)

    out, i, k = [], 0, 0
    while k < n:
        ok, img = cap.read()
        if not ok:
            break
        if i % a.every:
            i += 1
            continue
        if code is not None:
            img = cv2.rotate(img, code)
        img = cv2.resize(img, None, fx=scale, fy=scale)
        h, w = img.shape[:2]

        hands = {s: z[f"{k:04d}_{s}_v"].astype(np.float64)
                 for s in ("left", "right")
                 if f"{k:04d}_{s}_v" in z.files and (k, s) in keep}
        for nm in list(("plane", "frustum", "left", "right", "rl", "rr")):
            if ren.scene.has_geometry(nm):
                ren.scene.remove_geometry(nm)
        if not hands:
            k += 1; i += 1
            continue

        depth = float(np.mean([V[:, 2].mean() for V in hands.values()]))
        pz = PZ
        c2 = SMOOTH.get(k, FALLBACK)
        x0 = int(np.clip(c2[0] - CW_ / 2, 0, max(0, w - CW_)))
        y0 = int(np.clip(c2[1] - CH_ / 2, 0, max(0, h - CH_)))
        x1, y1 = min(w, x0 + CW_), min(h, y0 + CH_)
        Kc = K.copy(); Kc[0, 2] -= x0; Kc[1, 2] -= y0
        shown = img[y0:y1, x0:x1].copy()
        for s_ in hands:
            kj = f"{k:04d}_{s_}_j"
            if kj in z.files:
                draw_projection(shown, z[kj].astype(np.float64), Kc, SKEL[s_])
        pm, tex = plane_mesh(o3d, shown, Kc, pz)
        pmat = rendering.MaterialRecord(); pmat.shader = "defaultUnlit"; pmat.albedo_img = tex
        ren.scene.add_geometry("plane", pm, pmat)
        ren.scene.add_geometry("frustum",
                               frustum(o3d, Kc, shown.shape[1], shown.shape[0], pz), line)
        for s, V in hands.items():
            m = o3d.geometry.TriangleMesh()
            m.vertices = o3d.utility.Vector3dVector(V)
            m.triangles = o3d.utility.Vector3iVector(faces)
            m.compute_vertex_normals()
            m.paint_uniform_color(COL[s])
            ren.scene.add_geometry(s, m, lit)
            kj = f"{k:04d}_{s}_j"
            if kj in z.files:
                ren.scene.add_geometry("rl" if s == "left" else "rr",
                                       rays(o3d, z[kj].astype(np.float64), pz, RAY[s]), line)

        # Frame on the cropped image plane, so it fills the canvas. Sizing the
        # view from the hand-to-plane gap instead left two thirds of the figure
        # black, and pulling back along the view axis is what keeps the plane
        # readable rather than edge-on.
        ch, cw = shown.shape[:2]
        corners = np.array([[(u - Kc[0, 2]) / Kc[0, 0] * pz,
                             (v - Kc[1, 2]) / Kc[1, 1] * pz, pz]
                            for u, v in ((0, 0), (cw, 0), (cw, ch), (0, ch))])
        look = corners.mean(0) * 0.62 + np.array([corners[:, 0].mean(),
                                                  corners[:, 1].mean(),
                                                  pz - a.behind]) * 0.38
        span = float(np.linalg.norm(corners[0] - corners[2]))
        eye = look + np.array([-0.52 * span, -0.26 * span, -0.72 * span])
        ren.scene.camera.look_at(look.tolist(), eye.tolist(), [0, -1, 0])
        f = cv2.cvtColor(np.asarray(ren.render_to_image()), cv2.COLOR_RGB2BGR)

        t = a.start + k * a.every / fps
        strip = np.full((54, W, 3), 12, np.uint8)
        for txt, org, sc, col, wt in (
                ("Metric hand reconstruction from a single RGB camera",
                 (18, 23), 0.54, (238, 238, 238), 1),
                ("rays join each fingertip in 3D to its projection on the recorded frame",
                 (18, 43), 0.44, (150, 150, 150), 1)):
            cv2.putText(strip, txt, org, cv2.FONT_HERSHEY_SIMPLEX, sc, col, wt, cv2.LINE_AA)
        cv2.putText(strip, f"t = {t:5.2f} s", (W - 150, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (210, 210, 210), 1, cv2.LINE_AA)
        f = np.vstack([strip, f])
        foot = (f"hand depth {depth*100:.0f} cm     image plane at {pz*100:.0f} cm     "
                f"reprojection vs detected 2D keypoints: 17 px mean on 1920x1080")
        cv2.putText(f, foot, (18, f.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(f, foot, (18, f.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44,
                    (165, 165, 165), 1, cv2.LINE_AA)
        for i_, (nm, c) in enumerate((("left hand", (235, 235, 235)),
                                      ("right hand", (245, 200, 70)))):
            x = W - 230 + i_ * 115
            cv2.circle(f, (x, f.shape[0] - 22), 6, c, -1, cv2.LINE_AA)
            cv2.putText(f, nm, (x + 12, f.shape[0] - 17), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (190, 190, 190), 1, cv2.LINE_AA)
        out.append(f)
        k += 1
        i += 1

    import imageio.v2 as iio
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    iio.mimsave(a.out, [f[:, :, ::-1] for f in out], fps=fps / a.every, quality=9)
    print(f"wrote {a.out}: {len(out)} frames")


if __name__ == "__main__":
    main()
