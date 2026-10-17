"""The stage-1 pipeline on our own recorded footage, with scale from the ArUco tag.

Everything measured so far has run on HO-Cap, where the camera matrix is given. Here it is
recovered from the 180 mm tag by `own_calib.py`, which also establishes metric scale, and that
matters more than it sounds: the z over f coupling has limited every monocular estimate in this
project, and a known tag in the scene breaks it.

The chain is the same one validated on HO-Cap, so the numbers are comparable: detector, WiLoR ViT
for the MANO mesh, crop correction to remove the rotation an off-centre crop induces, PnP for
placement, then the virtual TCP. What is different is that there is no ground truth here, so the
report is about self-consistency rather than accuracy: how often the hand is found, how smooth the
trajectory is, and whether the grasp intervals line up with the tag-defined table plane.

Frames are read straight from the video rather than dumped to disk, which keeps a 4K clip from
becoming thousands of JPEGs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import hand_backends as hb
from crop_correction import apply as crop_apply
from pnp_pose import place, solve_hand_pose
from tcp import scale_free_aperture, tcp_from_hand

# Measured on the printed tag with a ruler, not the size requested of the printer: printers
# rescale, and every metric quantity downstream is proportional to this number.
TAG_MM = 150.0
OBJ = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], float) * (TAG_MM / 2000.0)


def load_calibration(path: Path, scale: float):
    """Camera matrix and distortion, preferring a ChArUco calibration over the tag-derived one.

    The two differ in more than accuracy. `own_calib.py` recovers a focal length from one square's
    vanishing points, assuming the principal point sits at the image centre and the lens has no
    distortion; it produces a 3x3 matrix and nothing else. A ChArUco calibration measures the
    principal point and five distortion coefficients as well, and on this camera undistortion moves
    a frame-corner pixel by tens of pixels, so ignoring it is not free.

    A ChArUco calibration is computed on already-upright frames, so its matrix must not be rotated
    again by `upright`; the tag-derived one is computed on the raw sideways frame and must be. The
    returned flag says which.
    """
    d = json.loads(path.read_text())
    K = np.array(d["K"], float)
    dist = np.array(d.get("dist", []), float) if d.get("dist") else None
    already_upright = dist is not None          # only the ChArUco path records distortion
    if scale != 1.0:
        K = K * scale
        K[2, 2] = 1.0
    return K, dist, already_upright


def tag_pose(gray, K, dist=None):
    """Camera pose of the tag, used both for metric scale and to track camera drift."""
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                  cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return None
    for c, i in zip(corners, ids.ravel()):
        if int(i) != 0:
            continue
        q = c.reshape(4, 2).astype(np.float64)
        if cv2.contourArea(q.astype(np.float32)) < 20000:
            continue
        ok, rvec, tvec = cv2.solvePnP(OBJ, q, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            return cv2.Rodrigues(rvec)[0], tvec.ravel()
    return None


def upright(img: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotate a frame the way a player would show it, and rotate the camera matrix with it.

    The phone writes `rotate=90` into the container. ffmpeg honours that tag, OpenCV does not, so
    `VideoCapture` hands back a sideways 3840x2160 frame. WiLoR is trained on upright hands, so
    feeding it the raw frame costs accuracy for no reason. Rotating clockwise maps (x, y) to
    (H-1-y, x), which swaps the focal terms and the principal point with it.
    """
    h = img.shape[0]
    out = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    Kr = np.array([[K[1, 1], 0, h - 1 - K[1, 2]],
                   [0, K[0, 0], K[0, 2]],
                   [0, 0, 1.0]])
    return out, Kr


def main(video: str, calib: Path, every: int, limit: int, scale: float, out: Path,
         viz: Path) -> None:
    from wilor_full import WiLoRFull

    K0, dist, already_upright = load_calibration(calib, 1.0)
    print(f"calibration from {calib.name}: fx {K0[0,0]:.0f}, "
          + ("with distortion, computed on upright frames"
             if already_upright else "focal only, no distortion"))
    det = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer="right")
    wf = WiLoRFull()

    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    K = K0 * scale
    K[2, 2] = 1.0
    # Distortion coefficients are dimensionless ratios of normalised image coordinates, so they do
    # not scale with the image; only the camera matrix does.
    distf = dist

    rows, shots = [], []
    i = 0
    while i < total and len(rows) < limit:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, full = cap.read()
        if not ok:
            break
        img = cv2.resize(full, None, fx=scale, fy=scale) if scale != 1.0 else full
        if already_upright:
            # the matrix already describes the upright frame; rotate the pixels only
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            Kf = K
        else:
            img, Kf = upright(img, K)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        tp = tag_pose(g, Kf, distf)

        hf = det(img)
        r = wf(img, is_right=True) if hf.ok else None
        if hf.ok and r is not None:
            J = crop_apply(r["joints_rel"].astype(np.float64), hf.uv.mean(0), Kf)
            uv = hf.uv.astype(np.float64)
            if distf is not None:
                # Undistort the keypoints rather than the whole frame: PnP then works in ideal
                # pinhole coordinates at a fraction of the cost, and the detector keeps seeing the
                # image it was trained on.
                uv = cv2.undistortPoints(uv.reshape(-1, 1, 2), Kf, distf,
                                         P=Kf).reshape(-1, 2)
            sol = solve_hand_pose(J, uv, Kf.astype(np.float32), None)
            if sol is not None:
                P = place(J, *sol[:2])
                p, R, _ = tcp_from_hand(P.astype(np.float32), 0.015, 0.095)
                ap = scale_free_aperture(P.astype(np.float32))
                row = dict(frame=i, ok=True, tcp=p.tolist(), ap=float(ap),
                           uv=hf.uv.mean(0).tolist(), score=float(hf.score),
                           joints=P.tolist())
                if tp is not None:
                    # the TCP expressed in the tag's frame, which is fixed to the table and so is
                    # the frame a robot would actually be commanded in
                    row["tcp_tag"] = (tp[0].T @ (p - tp[1])).tolist()
                    row["tag_t"] = tp[1].tolist()
                rows.append(row)
                if len(shots) < 5 and len(rows) % 10 == 1:
                    v = img.copy()
                    for a2, b2 in ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                                   (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14),
                                   (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)):
                        cv2.line(v, tuple(hf.uv[a2].astype(int)), tuple(hf.uv[b2].astype(int)),
                                 (60, 220, 60), 2, cv2.LINE_AA)
                    for u, vv in hf.uv.astype(int):
                        cv2.circle(v, (u, vv), 5, (255, 255, 255), -1)
                    uvp = (Kf @ p) / p[2]
                    cv2.drawMarker(v, (int(uvp[0]), int(uvp[1])), (40, 120, 255),
                                   cv2.MARKER_CROSS, 40, 4)
                    # crop to the hand so the result is actually inspectable
                    c0 = hf.uv.mean(0).astype(int)
                    half = int(max(hf.uv.max(0) - hf.uv.min(0)) * 1.6) + 60
                    x0 = max(0, c0[0] - half); x1 = min(v.shape[1], c0[0] + half)
                    y0 = max(0, c0[1] - half); y1 = min(v.shape[0], c0[1] + half)
                    v = v[y0:y1, x0:x1]
                    bar = np.full((34, v.shape[1], 3), 20, np.uint8)
                    cv2.putText(bar, f"f{i}  aperture {ap:.2f}  depth {p[2]*100:.0f}cm",
                                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1,
                                cv2.LINE_AA)
                    shots.append(np.vstack([bar, v]))
            else:
                rows.append(dict(frame=i, ok=False))
        else:
            rows.append(dict(frame=i, ok=False))
        i += every
    cap.release()

    good = [r for r in rows if r.get("ok")]
    print(f"\n{Path(video).name}: hand reconstructed in {len(good)}/{len(rows)} sampled frames "
          f"({100*len(good)/max(len(rows),1):.0f}%)")
    if not good:
        return
    P = np.array([r["tcp"] for r in good])
    d = np.linalg.norm(np.diff(P, axis=0), axis=1) * 1000
    print(f"TCP step between samples: median {np.median(d):.0f} mm, "
          f"90th percentile {np.percentile(d, 90):.0f} mm")
    # Bone-length coefficient of variation on the 3D joints: a hand is rigid between joints, so
    # any spread in a bone's length across frames is reconstruction error rather than motion. This
    # is the same self-consistency metric used on the earlier clips, so the numbers are comparable,
    # and it needs no ground truth, which this footage has none of.
    BONES = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),(10,11),(11,12),
             (0,13),(13,14),(14,15),(15,16),(0,17),(17,18),(18,19),(19,20)]
    Jall = np.array([r["joints"] for r in good])
    cvs = []
    for a2, b2 in BONES:
        L = np.linalg.norm(Jall[:, a2] - Jall[:, b2], axis=1)
        cvs.append(L.std() / max(L.mean(), 1e-9))
    print(f"bone-length CV over {len(good)} frames: mean {100*np.mean(cvs):.1f}%, "
          f"worst bone {100*np.max(cvs):.1f}%")
    span = np.linalg.norm(Jall[:, 5] - Jall[:, 17], axis=1)
    print(f"palm width (index to pinky knuckle): {span.mean()*1000:.0f} mm "
          f"+/- {span.std()*1000:.0f} mm  (a real hand is near 80 mm and does not change)")

    ap = np.array([r["ap"] for r in good])
    print(f"aperture: {ap.min():.2f} to {ap.max():.2f}, "
          f"closed (<0.3) on {100*np.mean(ap < 0.3):.0f}% of frames")
    wt = [r for r in good if "tcp_tag" in r]
    if wt:
        T = np.array([r["tcp_tag"] for r in wt])
        print(f"TCP in the tag frame, available on {len(wt)} frames: "
              f"x {T[:,0].min()*100:+.0f} to {T[:,0].max()*100:+.0f} cm, "
              f"y {T[:,1].min()*100:+.0f} to {T[:,1].max()*100:+.0f} cm, "
              f"z {T[:,2].min()*100:+.0f} to {T[:,2].max()*100:+.0f} cm")
        print("  (a workspace that size is the sanity check on metric scale)")
    out.write_text(json.dumps(rows, indent=2))
    print(f"wrote {out}")
    if shots:
        h = min(s.shape[0] for s in shots)
        grid = np.hstack([cv2.resize(s, (int(s.shape[1] * h / s.shape[0]), h)) for s in shots])
        cv2.imwrite(str(viz), grid)
        print(f"wrote {viz}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("video")
    a.add_argument("--calib", default=None,
                   help="ChArUco calibration json; falls back to the tag-derived one")
    a.add_argument("--every", type=int, default=6)
    a.add_argument("--limit", type=int, default=120)
    a.add_argument("--scale", type=float, default=0.5)
    a.add_argument("--out", default=None)
    a.add_argument("--viz", default=None)
    args = a.parse_args()
    stem = Path(args.video).stem
    main(args.video, Path(args.calib or f"../data/own/{stem}_calib.json"),
         args.every, args.limit, args.scale,
         Path(args.out or f"../data/own/{stem}_tcp.json"),
         Path(args.viz or f"../../experiments/11_own_recordings/figures/{stem}_hands.png"))
