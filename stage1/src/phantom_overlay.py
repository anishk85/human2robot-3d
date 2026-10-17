"""Phantom-style embodiment swap: erase the human hand, draw the robot gripper in its place.

The idea, from Phantom (arXiv 2503.00779), is that a policy trained on human video fails partly
because the *pixels* look wrong at deployment: it learned from images containing a hand and is
then shown images containing a gripper. Repainting the demonstration so it already shows a
gripper removes that gap before training rather than asking the policy to bridge it.

Everything needed is already in the pipeline. WiLoR's MANO mesh gives a hand silhouette far more
accurate than a segmentation network would, the virtual TCP gives where the gripper goes and how
it is turned, and the aperture gives how far open the jaws are.

The gripper is drawn as a parallel-jaw model built from boxes, projected through the real
intrinsics with painter's-algorithm shading. A photorealistic render would be better for actually
training a policy; this is enough to judge whether the geometry lands in the right place, which
is the open question.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def box(centre, size) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned box as (vertices, quad faces) in its own frame."""
    cx, cy, cz = centre
    sx, sy, sz = np.asarray(size) / 2.0
    v = np.array([[cx - sx, cy - sy, cz - sz], [cx + sx, cy - sy, cz - sz],
                  [cx + sx, cy + sy, cz - sz], [cx - sx, cy + sy, cz - sz],
                  [cx - sx, cy - sy, cz + sz], [cx + sx, cy - sy, cz + sz],
                  [cx + sx, cy + sy, cz + sz], [cx - sx, cy + sy, cz + sz]], np.float64)
    f = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4],
                  [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4]], np.int32)
    return v, f


def gripper_model(width: float, finger_len: float = 0.055, finger_thick: float = 0.016,
                  palm: float = 0.045) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A parallel-jaw gripper opened to `width`, in the TCP frame.

    The TCP sits between the fingertips, which is how our virtual TCP is defined, so the model is
    built backwards from there: fingers extend along -z toward the palm, and the jaws separate
    along x. That alignment is the whole point — if the human TCP and the gripper TCP mean the
    same thing, the swap is a rigid transform and nothing has to be learned.
    """
    half = max(width, 0.004) / 2.0
    parts = []
    for sx in (+1, -1):                       # two jaws
        parts.append(box([sx * (half + finger_thick / 2), 0, -finger_len / 2],
                         [finger_thick, finger_thick * 1.6, finger_len]))
    parts.append(box([0, 0, -finger_len - palm / 2], [half * 2 + finger_thick * 2.6,
                                                      finger_thick * 1.8, palm]))
    parts.append(box([0, 0, -finger_len - palm - 0.03], [0.05, 0.05, 0.06]))   # wrist stub

    verts, faces, part_id = [], [], []
    off = 0
    for i, (v, f) in enumerate(parts):
        verts.append(v)
        faces.append(f + off)
        part_id.append(np.full(len(f), i))
        off += len(v)
    return np.vstack(verts), np.vstack(faces), np.concatenate(part_id)


def project(pts: np.ndarray, K: np.ndarray) -> np.ndarray:
    uv = (K @ pts.T).T
    return uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6)


def draw_gripper(img: np.ndarray, verts_cam: np.ndarray, faces: np.ndarray,
                 part_id: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Painter's algorithm with simple facing-based shading."""
    out = img.copy()
    uv = project(verts_cam, K)
    depth = verts_cam[faces].mean(axis=1)[:, 2]
    base = np.array([[70, 70, 78], [70, 70, 78], [120, 120, 128], [150, 150, 158]], np.float32)
    for k in np.argsort(-depth):
        f = faces[k]
        tri = uv[f].astype(np.int32)
        v = verts_cam[f]
        n = np.cross(v[1] - v[0], v[2] - v[0])
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n = n / nn
        shade = 0.45 + 0.55 * abs(float(n[2]))          # facing the camera is brighter
        col = (base[min(part_id[k], len(base) - 1)] * shade).astype(int).tolist()
        cv2.fillConvexPoly(out, tri, col, cv2.LINE_AA)
        cv2.polylines(out, [tri], True, (30, 30, 34), 1, cv2.LINE_AA)
    return out


def hand_mask_from_mesh(verts_cam: np.ndarray, mano_faces: np.ndarray, K: np.ndarray,
                        shape: tuple[int, int], dilate: int = 9) -> np.ndarray:
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    uv = project(verts_cam, K)
    for f in mano_faces:
        cv2.fillConvexPoly(m, uv[f].astype(np.int32), 255)
    if dilate:
        m = cv2.dilate(m, np.ones((dilate, dilate), np.uint8))
    return m


def extend_to_arm(mask: np.ndarray, uv_wrist: np.ndarray, img: np.ndarray,
                  grow: int = 55) -> np.ndarray:
    """Extend the hand mask down the forearm.

    The mesh covers the hand only, but the arm is just as much of a domain gap: a policy can key
    on a sleeve as easily as on fingers. This grows the mask along the wrist direction using
    colour similarity, which is crude next to a segmentation model but needs no extra network and
    is easy to inspect.
    """
    h, w = mask.shape
    out = mask.copy()
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return out
    centre = np.array([xs.mean(), ys.mean()])
    direction = uv_wrist - centre
    nrm = np.linalg.norm(direction)
    if nrm < 1e-6:
        return out
    direction = direction / nrm
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    ref = lab[mask > 0].reshape(-1, 3).mean(0)
    for step in range(1, grow):
        p = (centre + direction * step * 6).astype(int)
        if not (0 <= p[0] < w and 0 <= p[1] < h):
            break
        patch = lab[max(0, p[1] - 22):p[1] + 22, max(0, p[0] - 22):p[0] + 22]
        if patch.size == 0:
            break
        close = np.linalg.norm(patch.reshape(-1, 3) - ref, axis=1) < 42
        if close.mean() < 0.25:
            break
        cv2.circle(out, tuple(p), 26, 255, -1)
    return out


def main(seq: str, cam: str, side: str, n: int, stride: int, out_path: Path) -> None:
    import yaml

    import hand_backends as hb
    from multiview import ROOT
    from pnp_pose import solve_hand_pose
    from tcp import scale_free_aperture, tcp_from_hand
    from wilor_full import WiLoRFull

    c = yaml.safe_load(open(ROOT / "calibration" / "intrinsics" / f"{cam}.yaml"))["color"]
    K = np.array([[c["fx"], 0, c["ppx"]], [0, c["fy"], c["ppy"]], [0, 0, 1]], np.float64)
    d = ROOT / "subject_1" / seq / cam

    det = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer=side)
    wf = WiLoRFull()
    mano_faces = np.asarray(wf.model.mano.faces_tensor.cpu().numpy(), np.int32)

    rows = []
    for ip in sorted(d.glob("color_*.jpg"))[::stride][:n]:
        img = cv2.imread(str(ip))
        if img is None:
            continue
        hf = det(img)
        r = wf(img, is_right=(side == "right"))
        if r is None or not hf.ok:
            continue
        J = r["joints_rel"].astype(np.float64)
        V = r["vertices"].astype(np.float64)
        V = V - V.mean(0) + J.mean(0)
        sol = solve_hand_pose(J, hf.uv, K.astype(np.float32), None)
        if sol is None:
            continue
        R, t, _ = sol
        Vc, Jc = (V @ R.T) + t, (J @ R.T) + t

        # 1. erase the hand
        mask = hand_mask_from_mesh(Vc, mano_faces, K, img.shape[:2])
        mask = extend_to_arm(mask, hf.uv[0], img)
        erased = cv2.inpaint(img, mask, 7, cv2.INPAINT_TELEA)

        # 2. place the gripper at the virtual TCP, opened to the measured aperture
        p_tcp, R_tcp, _ = tcp_from_hand(Jc.astype(np.float32), 0.015, 0.095)
        ap = scale_free_aperture(Jc.astype(np.float32))
        width = 0.004 + ap * 0.081
        gv, gf, gid = gripper_model(width)
        gv_cam = (gv @ R_tcp.T) + p_tcp
        composed = draw_gripper(erased, gv_cam, gf, gid, K)

        tiles = []
        for im, lab in ((img, "human demonstration"),
                        (cv2.addWeighted(img, 0.6,
                                         cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), 0.4, 0),
                         "hand+arm mask (MANO mesh)"),
                        (erased, "inpainted"),
                        (composed, f"gripper at TCP, {width*1000:.0f} mm open")):
            bar = np.full((30, im.shape[1], 3), 22, np.uint8)
            cv2.putText(bar, lab, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1,
                        cv2.LINE_AA)
            tiles.append(np.vstack([bar, im]))
        rows.append(np.hstack(tiles))

    if not rows:
        print("nothing rendered")
        return
    grid = np.vstack(rows)
    head = np.full((42, grid.shape[1], 3), 22, np.uint8)
    cv2.putText(head, "Phantom-style embodiment swap: erase the hand, draw the gripper at the "
                      "virtual TCP with the measured aperture",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), np.vstack([head, grid]))
    print(f"wrote {out_path}  ({len(rows)} frames)")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seq", default="20231025_170231")
    a.add_argument("--cam", default="105322251564")
    a.add_argument("--hand", default="right")
    a.add_argument("--n", type=int, default=4)
    a.add_argument("--stride", type=int, default=70)
    a.add_argument("--out", default="../../experiments/09_phantom_embodiment_swap/figures/11_phantom_swap.png")
    args = a.parse_args()
    main(args.seq, args.cam, args.hand, args.n, args.stride, Path(args.out))
