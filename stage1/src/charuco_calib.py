"""Calibrate the phone camera from a ChArUco sweep.

Until now the focal length came from the vanishing points of a single ArUco square, which assumes
the principal point sits exactly at the image centre and that the lens has no distortion. Neither is
true of a phone, and neither can be checked from one square. A ChArUco board seen in many poses
gives all of it from data: fx, fy, cx, cy and the distortion coefficients, plus a reprojection error
that says how far to trust them.

Frames are rotated upright before detection, the same way `own_pipeline.upright` rotates them, so
the matrix this produces is directly usable there rather than needing transforming afterwards.

The board is the one in `markers/aruco_targets_A4.pdf`: 6 by 8 squares of 25 mm with 18 mm markers
in DICT_5X5_100, chosen so its markers cannot be confused with the 4x4 scene and object tags. If the
printed board measured something other than 25 mm per square, pass the measured value: every metric
quantity downstream scales with it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

COLS, ROWS = 6, 8
SQUARE_MM, MARKER_MM = 25.0, 18.0
DICT = cv2.aruco.DICT_5X5_100


def collect(video: str, board, adict, every: int, min_corners: int, max_views: int,
            K=None, dist=None, skip_start: float = 0.0, skip_end: float = 0.0,
            rotate: bool = True):
    """Corners from frames spread through the clip. With K and dist supplied, corner interpolation
    is distortion-aware, which is the refinement pass the OpenCV sample performs: its first pass
    calibrates on the markers alone, then re-interpolates the chessboard corners using that result.
    Corner positions near the frame edge move by several pixels once distortion is accounted for,
    and those are exactly the views that constrain the distortion model.
    """
    try:
        if K is not None:
            cp = cv2.aruco.CharucoParameters()
            cp.cameraMatrix, cp.distCoeffs = K, dist
            cp.tryRefineMarkers = True
            det = cv2.aruco.CharucoDetector(board, cp)
        else:
            det = cv2.aruco.CharucoDetector(board)
        new_api = True
    except AttributeError:
        det, new_api = None, False
    adet = cv2.aruco.ArucoDetector(adict, cv2.aruco.DetectorParameters())

    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # Clips open and close with handling: the phone settling, a hand reaching for stop, the board
    # out of position. Those frames often detect perfectly and are still the wrong geometry.
    first = int(round(fps * skip_start))
    last = total - int(round(fps * skip_end))
    cs, ids, sharp, size, seen = [], [], [], None, 0
    for f in range(first, last, every):
        if len(cs) >= max_views:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        # Rotating is optional. A camera matrix is only meaningful paired with the frame
        # orientation it was computed on, and getting that pairing wrong is invisible to
        # reprojection error while putting tens of degrees into recovered 3D poses, so it is
        # safer to calibrate on the frames OpenCV actually returns and rotate nothing.
        if rotate:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        size = g.shape[::-1]
        seen += 1
        if new_api:
            cc, ci, _, _ = det.detectBoard(g)
        else:
            mc, mi, _ = adet.detectMarkers(g)
            if mi is None or len(mi) < 4:
                continue
            _, cc, ci = cv2.aruco.interpolateCornersCharuco(mc, mi, g, board)
        if cc is None or len(cc) < min_corners:
            continue
        # Sharpness of the board itself, not of the frame. A hand-held board can smear while the
        # static background stays crisp, so a whole-frame measure would pass exactly the views that
        # hurt most: corner positions in a blurred view are biased, not merely noisy, and the
        # calibration absorbs that bias into the intrinsics.
        q = cc.reshape(-1, 2)
        x0, y0 = np.clip(q.min(0).astype(int) - 10, 0, None)
        x1, y1 = q.max(0).astype(int) + 10
        patch = g[y0:min(y1, g.shape[0]), x0:min(x1, g.shape[1])]
        if patch.size < 100:
            continue
        cs.append(cc)
        ids.append(ci)
        sharp.append(float(cv2.Laplacian(patch, cv2.CV_64F).var()))
    cap.release()
    return cs, ids, np.array(sharp), size, seen


def main(video: str, every: int, min_corners: int, max_views: int, square_mm: float,
         marker_mm: float, equiv_mm: float, drop_blur: float, refine: bool,
         top_k: int, skip_start: float, skip_end: float, rotate: bool,
         out: Path) -> None:
    d = cv2.aruco.getPredefinedDictionary(DICT)
    board = cv2.aruco.CharucoBoard((COLS, ROWS), square_mm / 1000.0, marker_mm / 1000.0, d)
    cs, ids, sharp, size, seen = collect(video, board, d, every, min_corners, max_views,
                                         skip_start=skip_start, skip_end=skip_end,
                                         rotate=rotate)
    # Keeping only the sharpest views by rank, rather than by percentile, is what makes a clip
    # recorded with continuous sweeping usable at all: most of its frames are blurred past decoding,
    # but the moments where the hand slowed are still in there, and ranking finds them.
    if top_k and len(cs) > top_k:
        order = np.argsort(sharp)[::-1][:top_k]
        order = np.sort(order)
        cs = [cs[i] for i in order]
        ids = [ids[i] for i in order]
        sharp = sharp[order]
        print(f"kept the {top_k} sharpest of {seen} scanned frames")
    print(f"{Path(video).name}: {len(cs)} views detected from {seen} sampled frames, "
          f"upright frame {size[0]}x{size[1]}")
    if len(cs) < 8:
        print("too few views to calibrate")
        return

    keep = np.ones(len(cs), bool)
    if drop_blur > 0 and len(cs) > 20:
        cut = float(np.percentile(sharp, drop_blur))
        keep = sharp >= cut
        print(f"board sharpness (Laplacian variance): "
              f"{sharp.min():.0f} / {np.median(sharp):.0f} / {sharp.max():.0f} "
              f"min/median/max")
        print(f"dropping the blurriest {drop_blur}% below {cut:.0f}: "
              f"{len(cs) - int(keep.sum())} views removed, {int(keep.sum())} kept")
    idx = np.flatnonzero(keep)
    cs = [cs[i] for i in idx]
    ids = [ids[i] for i in idx]
    n = [len(c) for c in cs]
    print(f"corners per kept view: min {min(n)}, median {int(np.median(n))}, max {max(n)} "
          f"of {(COLS-1)*(ROWS-1)} on the board")

    # cv2.aruco.calibrateCameraCharuco was removed in recent OpenCV. Build the correspondences
    # explicitly instead: the board knows where each chessboard corner sits in its own frame, so
    # each view contributes the 3D points its detected ids refer to against the 2D points found.
    chess = board.getChessboardCorners()
    obj_pts = [chess[i.ravel()].astype(np.float32) for i in ids]
    img_pts = [c.reshape(-1, 1, 2).astype(np.float32) for c in cs]
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    print(f"pass 1: RMS {rms:.3f} px, fx {K[0,0]:.1f}")

    # Refinement pass: re-detect with the distortion now known, then recalibrate.
    if refine:
        cs2, ids2, sharp2, _, _ = collect(video, board, d, every, min_corners, max_views, K, dist)
        if len(cs2) >= 12:
            if drop_blur > 0 and len(cs2) > 20:
                k2 = sharp2 >= float(np.percentile(sharp2, drop_blur))
                cs2 = [c for c, m in zip(cs2, k2) if m]
                ids2 = [i for i, m in zip(ids2, k2) if m]
            o2 = [chess[i.ravel()].astype(np.float32) for i in ids2]
            p2 = [c.reshape(-1, 1, 2).astype(np.float32) for c in cs2]
            rms2, K2, dist2, rv2, tv2 = cv2.calibrateCamera(o2, p2, size, None, None)
            print(f"pass 2: RMS {rms2:.3f} px, fx {K2[0,0]:.1f}  "
                  f"({len(cs2)} views, distortion-aware corners)")
            if rms2 < rms:
                rms, K, dist, rvecs, tvecs = rms2, K2, dist2, rv2, tv2
            else:
                print("        pass 2 did not improve; keeping pass 1")
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    w, h = size
    print(f"\nreprojection RMS {rms:.3f} px  (below about 0.5 is a sound calibration)")
    print(f"fx {fx:8.1f}   fy {fy:8.1f}   fy/fx {fy/fx:.4f}  (square pixels means ~1.000)")
    print(f"cx {cx:8.1f}   cy {cy:8.1f}   frame centre ({w/2:.1f}, {h/2:.1f})")
    print(f"principal point offset {cx-w/2:+.1f}, {cy-h/2:+.1f} px "
          f"= {100*abs(cx-w/2)/w:.2f}%, {100*abs(cy-h/2)/h:.2f}% of the frame")
    k = dist.ravel()
    print(f"distortion  k1 {k[0]:+.4f}  k2 {k[1]:+.4f}  p1 {k[2]:+.4f}  p2 {k[3]:+.4f}  "
          f"k3 {k[4]:+.4f}")

    # A calibration is only as good as the variety of poses behind it: a board always seen from
    # the same distance and angle leaves focal length and distortion traded off against each other.
    dists = np.array([float(np.linalg.norm(t)) for t in tvecs])
    angs = np.array([float(np.degrees(np.linalg.norm(r))) for r in rvecs])
    print(f"pose variety: board distance {dists.min()*100:.0f}-{dists.max()*100:.0f} cm "
          f"(median {np.median(dists)*100:.0f}), rotation magnitude "
          f"{angs.min():.0f}-{angs.max():.0f} deg")

    corner = np.array([[[2.0, 2.0]]], np.float32)
    und = cv2.undistortPoints(corner, K, dist, P=K)
    shift = float(np.linalg.norm(und - corner))
    print(f"\nundistorting moves a frame-corner pixel by {shift:.1f} px "
          f"-- this is what the single-square estimate was ignoring")

    if equiv_mm > 0:
        # The container reports a 35mm-equivalent focal length; convert it to pixels along the
        # frame's long axis as an independent check on the calibration.
        long_px = max(w, h)
        pred = long_px / (2 * np.tan(np.radians(2 * np.degrees(
            np.arctan(36.0 / (2 * equiv_mm))) / 2)))
        got = max(fx, fy)
        crop = got / pred
        print(f"metadata reports {equiv_mm:.2f} mm equivalent, which is the *stills* figure: "
              f"about {pred:.0f} px")
        print(f"calibration gives {got:.0f} px, implying a {crop:.2f}x video crop and an effective "
              f"{equiv_mm*crop:.0f} mm equivalent -- phones do crop the sensor for 4K video, so a "
              f"value above 1.0 here is expected rather than an error")

    out.parent.mkdir(parents=True, exist_ok=True)
    # Record the frame convention alongside the matrix. Without it a K is ambiguous, which is
    # exactly how a 27 to 53 degree pose error got into this project unnoticed.
    out.write_text(json.dumps(dict(video=video, rms=float(rms), K=K.tolist(),
                                   dist=dist.ravel().tolist(), size=list(size), views=len(cs),
                                   square_mm=square_mm, marker_mm=marker_mm,
                                   frame="rotated_90_cw" if rotate else "as_decoded"),
                              indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("video")
    a.add_argument("--every", type=int, default=12)
    a.add_argument("--min-corners", type=int, default=12)
    a.add_argument("--max-views", type=int, default=70)
    a.add_argument("--square-mm", type=float, default=SQUARE_MM)
    a.add_argument("--marker-mm", type=float, default=MARKER_MM)
    a.add_argument("--equiv-mm", type=float, default=25.168)
    a.add_argument("--no-rotate", action="store_true",
                   help="calibrate on the frames OpenCV returns, without rotating")
    a.add_argument("--skip-start", type=float, default=0.0)
    a.add_argument("--skip-end", type=float, default=0.0)
    a.add_argument("--top-k", type=int, default=0,
                   help="scan densely, then keep only this many sharpest views")
    a.add_argument("--no-refine", action="store_true",
                   help="skip the distortion-aware second pass")
    a.add_argument("--drop-blur", type=float, default=25.0,
                   help="discard this percentage of views, blurriest first")
    a.add_argument("--out", default="../data/own/charuco_calib.json")
    args = a.parse_args()
    main(args.video, args.every, args.min_corners, args.max_views, args.square_mm,
         args.marker_mm, args.equiv_mm, args.drop_blur, not args.no_refine,
         args.top_k, args.skip_start, args.skip_end, not args.no_rotate,
         Path(args.out))
