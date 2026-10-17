"""Correct the rotation a square crop silently introduces.

A hand-pose network sees a square crop, not the full image, and it is trained on crops that are
centred. When the hand actually sits away from the principal point, the camera looks at it along
a slanted ray, and a rigid object viewed along a slanted ray appears rotated compared with the
same object viewed down the optical axis. The network, having only the crop, reports the pose it
would have if the hand were centred, and the difference is a real rotation error that grows with
distance from the image centre.

The literature calls this crop-induced distortion or the perspective coupling effect, and it is
one of the things Root-PnP and HandDGP address. The correction is purely geometric: compute the
rotation taking the optical axis onto the crop's viewing ray, and apply it to the predicted pose.

Whether it matters here is an empirical question, since it depends on how far off-centre hands
are in our footage, and that is what `measure` answers.
"""
from __future__ import annotations

import numpy as np


def crop_ray(centre_uv: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Unit viewing ray through a pixel, in camera coordinates."""
    x = (centre_uv[0] - K[0, 2]) / K[0, 0]
    y = (centre_uv[1] - K[1, 2]) / K[1, 1]
    v = np.array([x, y, 1.0], float)
    return v / np.linalg.norm(v)


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation taking unit vector `a` onto unit vector `b` (Rodrigues, shortest arc)."""
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    c = float(np.dot(a, b))
    if s < 1e-9:
        return np.eye(3) if c > 0 else -np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (s ** 2))


def correction(centre_uv: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Rotation taking a crop-frame prediction into the real camera frame."""
    return rotation_between(np.array([0.0, 0.0, 1.0]), crop_ray(centre_uv, K))


def apply(joints: np.ndarray, centre_uv: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Rotate a root-relative prediction out of the crop frame."""
    R = correction(centre_uv, K)
    c = joints.mean(0)
    return (joints - c) @ R.T + c


def offset_angle_deg(centre_uv: np.ndarray, K: np.ndarray) -> float:
    """How far off-axis the crop is, which bounds how much this correction can matter."""
    return float(np.degrees(np.arccos(np.clip(crop_ray(centre_uv, K)[2], -1, 1))))


def measure(seq: str = "20231025_170231", cam: str = "105322251564", side: str = "right",
            n: int = 30, stride: int = 10) -> None:
    """Does the correction reduce TCP rotation error on real data?"""
    import cv2
    import yaml

    import hand_backends as hb
    import tcp_frames as tf
    from multiview import ROOT
    from pnp_pose import place, solve_hand_pose
    from wilor_full import WiLoRFull

    c = yaml.safe_load(open(ROOT / "calibration" / "intrinsics" / f"{cam}.yaml"))["color"]
    K = np.array([[c["fx"], 0, c["ppx"]], [0, c["fy"], c["ppy"]], [0, 0, 1]], float)
    d = ROOT / "subject_1" / seq / cam
    want = 0 if side == "right" else 1

    det = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer=side)
    wf = WiLoRFull()

    raw, corrected, offsets = [], [], []
    raw_pnp, corr_pnp = [], []
    for lp in sorted(d.glob("label_*.npz"))[::stride][:n]:
        idx = lp.stem.split("_")[1]
        ip = d / f"color_{idx}.jpg"
        if not ip.exists():
            continue
        gt = np.load(lp, allow_pickle=True)["hand_joints_3d"][want].astype(float)
        if not np.isfinite(gt).all() or np.allclose(gt, -1):
            continue
        img = cv2.imread(str(ip))
        hf = det(img)
        if not hf.ok:
            continue
        r = wf(img, is_right=(side == "right"))
        if r is None:
            continue
        J = r["joints_rel"].astype(float)
        centre = hf.uv.mean(0)
        offsets.append(offset_angle_deg(centre, K))

        gtR = tf.frame_three_point(gt)
        raw.append(tf.rot_err_deg(tf.frame_three_point(J - J[0] + gt[0]), gtR))
        Jc = apply(J, centre, K)
        corrected.append(tf.rot_err_deg(tf.frame_three_point(Jc - Jc[0] + gt[0]), gtR))

        for src, store in ((J, raw_pnp), (Jc, corr_pnp)):
            sol = solve_hand_pose(src, hf.uv, K.astype(np.float32), None)
            if sol is not None:
                store.append(tf.rot_err_deg(
                    tf.frame_three_point(place(src, *sol[:2])), gtR))

    if not raw:
        print("no frames")
        return
    print(f"n={len(raw)} frames\n")
    print(f"crop offset from the optical axis: mean {np.mean(offsets):.1f} deg, "
          f"max {np.max(offsets):.1f} deg")
    print(f"  (this bounds how much the correction can possibly change)\n")
    print(f"{'':28s} {'raw':>10} {'crop-corrected':>16}")
    print("-" * 56)
    print(f"{'TCP rotation, wrist-anchored':28s} {np.mean(raw):8.1f} deg {np.mean(corrected):13.1f} deg")
    if raw_pnp and corr_pnp:
        print(f"{'TCP rotation, after PnP':28s} {np.mean(raw_pnp):8.1f} deg "
              f"{np.mean(corr_pnp):13.1f} deg")


if __name__ == "__main__":
    measure()
