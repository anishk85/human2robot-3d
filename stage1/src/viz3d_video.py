"""A 3D view of what the pipeline actually computes, rendered to video.

The numbers the pipeline reports -- a hand in camera coordinates, a crop correction, a TCP frame --
are hard to judge as numbers. This renders the geometry instead: the camera's frustum, the video
frame sitting on the image plane at its true scale, the reconstructed MANO mesh floating in front
of it, and rays from the mesh down to where each vertex lands in the image. If the reconstruction
is right, the rays converge on the hand in the photograph.

Two meshes are drawn. The white one is WiLoR's output placed by PnP as-is. The green one has the
crop correction applied first -- the rotation that an off-centre crop induces, which took TCP
rotation error from 24.4 degrees to 9.2 on HO-Cap. Seeing them side by side is the clearest
statement of what that correction does, because the difference is a rotation about the hand's own
centre and is invisible in any single projected view.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

import table_mask
import open3d as o3d
import open3d.visualization.rendering as rendering

import hand_backends as hb
from crop_correction import apply as crop_apply
from pnp_pose import place, solve_hand_pose
from tcp import closure_signal, scale_free_aperture, tcp_from_hand

W, H = 1280, 720
PLANE_MARGIN = 0.45            # how far beyond the hand to hang the plane, metres
ACCENT = (0.22, 0.74, 0.97)    # cyan, RGB for Open3D
ACCENT_BGR = (247, 189, 56)    # the same colour, BGR for OpenCV text


def rotation_of(video: str) -> int:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                              "-show_entries", "stream_tags=rotate", "-of", "json", video],
                             capture_output=True, text=True, timeout=60).stdout
        for st in json.loads(out).get("streams", []):
            r = st.get("tags", {}).get("rotate")
            if r is not None:
                return int(float(r)) % 360
    except Exception:
        pass
    return 0


def mat(colour, lit=True, alpha=1.0):
    m = rendering.MaterialRecord()
    m.shader = "defaultLitTransparency" if alpha < 1.0 else ("defaultLit" if lit
                                                             else "unlitLine")
    m.base_color = (*colour, alpha)
    if not lit:
        m.line_width = 1.6
    return m


def image_plane(img: np.ndarray, K: np.ndarray, z: float):
    """The video frame as a textured quad, at the size it really subtends at distance z."""
    h, w = img.shape[:2]
    corners = []
    for u, v in ((0, 0), (w, 0), (w, h), (0, h)):
        corners.append([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])
    v3 = np.array(corners, np.float32)
    m = o3d.geometry.TriangleMesh()
    m.vertices = o3d.utility.Vector3dVector(v3)
    m.triangles = o3d.utility.Vector3iVector(np.array([[0, 1, 2], [0, 2, 3]], np.int32))
    # v flipped: image row 0 is the top, but the quad's first corner is its origin
    m.triangle_uvs = o3d.utility.Vector2dVector(
        np.array([[0, 1], [1, 1], [1, 0], [0, 1], [1, 0], [0, 0]], np.float64))
    m.triangle_material_ids = o3d.utility.IntVector([0, 0])
    m.compute_vertex_normals()
    # The texture is handed back separately rather than attached to the mesh: a material cannot
    # take ownership of an image the mesh already holds, which raises a pybind holder error.
    tex = o3d.geometry.Image(np.ascontiguousarray(img[:, :, ::-1]))
    return m, tex


def lineset(pts: np.ndarray, lines: np.ndarray, colour) -> o3d.geometry.LineSet:
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(pts)
    ls.lines = o3d.utility.Vector2iVector(lines)
    ls.colors = o3d.utility.Vector3dVector(np.tile(colour, (len(lines), 1)))
    return ls


def frustum(K, w, h, z):
    corners = [[(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z]
               for u, v in ((0, 0), (w, 0), (w, h), (0, h))]
    pts = np.array([[0, 0, 0]] + corners)
    lines = np.array([[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]])
    return lineset(pts, lines, (0.55, 0.55, 0.6))


def grid(n=14, step=0.1, y=0.42, z0=0.1):
    pts, lines = [], []
    for i in range(n + 1):
        x = (i - n / 2) * step
        pts += [[x, y, z0], [x, y, z0 + n * step]]
        lines.append([len(pts) - 2, len(pts) - 1])
        zz = z0 + i * step
        pts += [[-n / 2 * step, y, zz], [n / 2 * step, y, zz]]
        lines.append([len(pts) - 2, len(pts) - 1])
    return lineset(np.array(pts), np.array(lines), (0.22, 0.22, 0.26))


def main(video: str, calib: Path, start: float, n: int, every: int, out: Path,
         mask_table: bool = False) -> None:
    from wilor_full import WiLoRFull

    cal = json.loads(calib.read_text())
    K_full = np.array(cal["K"], float)
    dist = np.array(cal["dist"], float) if cal.get("dist") else None
    scale = 0.5
    K = K_full * scale
    K[2, 2] = 1.0

    det = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer="right")
    wf = WiLoRFull()
    faces = np.asarray(wf.model.mano.faces_tensor.cpu().numpy(), np.int32)

    rot = rotation_of(video)
    code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rot)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    ren = rendering.OffscreenRenderer(W, H)
    ren.scene.set_background([0.039, 0.043, 0.055, 1.0])
    ren.scene.scene.set_sun_light([-0.3, -0.8, -0.5], [1, 1, 1], 70000)
    ren.scene.scene.enable_sun_light(True)

    out.mkdir(parents=True, exist_ok=True)
    kept = 0
    f0 = int(start * fps)
    for f in range(f0, total, every):
        if kept >= n:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            break
        if code is not None:
            img = cv2.rotate(img, code)
        img = cv2.resize(img, None, fx=scale, fy=scale)
        if mask_table:
            # Cosmetic only, and only on the texture that gets displayed: the
            # hand reconstruction below still runs on the unmodified frame.
            img_disp = table_mask.build(img, K, dist)[0]
        else:
            img_disp = img
        hf = det(img)
        r = wf(img, is_right=True) if hf.ok else None
        if not hf.ok or r is None:
            continue
        J0 = r["joints_rel"].astype(np.float64)
        V0 = r["vertices"].astype(np.float64)
        V0 = V0 - V0.mean(0) + J0.mean(0)
        centre = hf.uv.mean(0)
        Jc, Vc = crop_apply(J0, centre, K), crop_apply(V0, centre, K)
        uv = hf.uv.astype(np.float64)
        if dist is not None:
            uv = cv2.undistortPoints(uv.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
        sol_raw, sol_cor = solve_hand_pose(J0, uv, K.astype(np.float32), None), \
            solve_hand_pose(Jc, uv, K.astype(np.float32), None)
        if sol_raw is None or sol_cor is None:
            continue
        Vraw, Vcor = place(V0, *sol_raw[:2]), place(Vc, *sol_cor[:2])
        Jcor = place(Jc, *sol_cor[:2])

        # Hang the plane beyond the hand so the rays run from the mesh outward onto the image,
        # which is the relationship being shown; a plane in front of the hand hides it.
        plane_z = float(Vcor[:, 2].mean()) + PLANE_MARGIN

        ren.scene.clear_geometry()
        ren.scene.add_geometry("grid", grid(y=0.45, z0=0.15),
                               mat((0.22, 0.22, 0.26), lit=False))
        ren.scene.add_geometry("frustum", frustum(K, img.shape[1], img.shape[0], plane_z),
                               mat((0.55, 0.55, 0.6), lit=False))
        plane, tex = image_plane(img_disp, K, plane_z)
        pm = rendering.MaterialRecord()
        pm.shader = "defaultUnlit"          # show the photograph at its own brightness
        pm.albedo_img = tex
        pm.base_color = (1.0, 1.0, 1.0, 1.0)
        ren.scene.add_geometry("plane", plane, pm)

        # Both meshes are the same hand, before and after the crop correction, so left in place
        # they sit inside one another. The raw one is offset sideways for legibility only; the
        # rotation between them, printed below, is the real quantity.
        offset = np.array([-0.16, 0.0, 0.0])
        for name, V, col, alpha in (("raw", Vraw + offset, (0.88, 0.89, 0.92), 0.95),
                                    ("cor", Vcor, ACCENT, 0.95)):
            m = o3d.geometry.TriangleMesh()
            m.vertices = o3d.utility.Vector3dVector(V)
            m.triangles = o3d.utility.Vector3iVector(faces)
            m.compute_vertex_normals()
            ren.scene.add_geometry(f"hand_{name}", m, mat(col, alpha=alpha))

        # rays from a sample of corrected mesh vertices to where they land on the image plane
        sel = np.linspace(0, len(Vcor) - 1, 48).astype(int)
        pts, lines = [], []
        for i in sel:
            p = Vcor[i]
            if p[2] <= 1e-3:
                continue
            hit = p * (plane_z / p[2])
            pts += [p.tolist(), hit.tolist()]
            lines.append([len(pts) - 2, len(pts) - 1])
        if lines:
            ren.scene.add_geometry("rays", lineset(np.array(pts), np.array(lines), ACCENT),
                                   mat(ACCENT, lit=False))

        # Frame the hand and the image plane together, viewed from the side so the rays are
        # seen edge-on rather than down their own axis.
        hand_c = Vcor.mean(0)
        look = hand_c.copy()
        look[2] = (hand_c[2] + plane_z) / 2.0
        span = max(plane_z - hand_c[2], 0.3)
        # back far enough that the whole image plane and both meshes fit
        eye = look + np.array([-3.4 * span, -1.35 * span, -1.5 * span])
        ren.setup_camera(42.0, look.astype(np.float64), eye.astype(np.float64),
                         np.array([0.0, -1.0, 0.0]))
        rgb = np.asarray(ren.render_to_image())
        vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        p_tcp, R_tcp, _ = tcp_from_hand(Jcor.astype(np.float32), 0.015, 0.095)
        ap = scale_free_aperture(Jcor.astype(np.float32))
        cl = closure_signal(Jcor.astype(np.float32))
        delta = float(np.degrees(np.arccos(np.clip(
            (np.trace(sol_raw[0].T @ sol_cor[0]) - 1) / 2, -1, 1))))
        cv2.putText(vis, f"t = {f/fps:5.2f}s", (26, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (210, 210, 215), 2, cv2.LINE_AA)
        cv2.putText(vis, "crop correction", (26, H - 96), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (150, 150, 155), 1, cv2.LINE_AA)
        cv2.putText(vis, f"{delta:.1f} deg", (26, H - 62), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                    ACCENT_BGR, 2, cv2.LINE_AA)
        cv2.putText(vis, f"depth {p_tcp[2]*100:.0f} cm   closure {cl:.2f}   aperture {ap:.2f}",
                    (26, H - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (190, 190, 195), 1, cv2.LINE_AA)
        cv2.putText(vis, "white = raw WiLoR + PnP  (offset to show)", (W - 430, H - 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (225, 225, 225), 1, cv2.LINE_AA)
        cv2.putText(vis, "cyan  = crop-corrected, in place", (W - 430, H - 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, ACCENT_BGR, 1, cv2.LINE_AA)
        cv2.imwrite(str(out / f"{kept:05d}.png"), vis)
        kept += 1
        if kept % 10 == 0:
            print(f"  {kept} frames", flush=True)
    cap.release()
    print(f"rendered {kept} frames to {out}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("video")
    a.add_argument("--calib", default="../data/own/charuco_realme_v3.json")
    a.add_argument("--start", type=float, default=0.0)
    a.add_argument("--n", type=int, default=120)
    a.add_argument("--every", type=int, default=3)
    a.add_argument("--mask-table", action="store_true",
                   help="fade everything off the work surface (cosmetic)")
    a.add_argument("--out", default=None)
    args = a.parse_args()
    o = Path(args.out or f"../data/own/viz3d_{Path(args.video).stem}")
    main(args.video, Path(args.calib), args.start, args.n, args.every, o, args.mask_table)
