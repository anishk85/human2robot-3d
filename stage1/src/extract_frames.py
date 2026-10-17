"""Extract frames from a clip at a fixed time interval, with a detection overlay beside each one.

Two directories per clip, next to the video: `raw` holds the frames as the pipeline sees them, and
`det` holds the same frames annotated with everything found. Looking at the annotated frames is the
fastest way to catch the failures that do not announce themselves -- a board detected in every frame
but always face-on, a tag occluded by the hand for a stretch, a die pip pattern decoding as a
marker.

Both the 4x4 dictionary used for scene and object tags and the 5x5 dictionary used for the
calibration board are searched, so one pass covers calibration clips and demonstration clips alike.
Rotation is read from the container rather than assumed: ffmpeg honours the rotate tag and OpenCV
does not, so frames arrive sideways unless it is applied by hand.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

TAG_DICT = cv2.aruco.DICT_4X4_50        # scene tags 0-1, object tags 10-15
BOARD_DICT = cv2.aruco.DICT_5X5_100     # calibration board
MIN_TAG_AREA = 2000                     # rejects pip patterns and other small false positives


ROT_CODE = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def _probe(video: str, entries: str) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                          "-show_entries", entries, "-of", "json", video],
                         capture_output=True, text=True, timeout=60).stdout
    return json.loads(out) if out.strip() else {}


def rotation_of(video: str) -> int:
    """The container's display rotation, which ffmpeg honours and OpenCV ignores.

    Queried one section at a time: combining `stream_tags` with `side_data` in a single
    -show_entries makes ffprobe dump packets instead, which silently yields no rotation and so
    sideways frames. Newer files carry it as a displaymatrix side-data rotation, with the opposite
    sign convention to the legacy tag.
    """
    try:
        for st in _probe(video, "stream_tags=rotate").get("streams", []):
            r = st.get("tags", {}).get("rotate")
            if r is not None:
                return int(float(r)) % 360
    except Exception:
        pass
    try:
        for st in _probe(video, "stream_side_data_list").get("streams", []):
            for sd in st.get("side_data_list", []) or []:
                if "rotation" in sd:
                    return int(-float(sd["rotation"])) % 360
    except Exception:
        pass
    return 0


def apply_rotation(img, deg: int):
    code = ROT_CODE.get(deg % 360)
    return img if code is None else cv2.rotate(img, code)


def main(video: str, interval: float, scale: float, skip_start: float,
         skip_end: float, out_root: Path | None) -> None:
    vp = Path(video)
    root = (out_root or vp.parent) / f"{vp.stem}_frames"
    (root / "raw").mkdir(parents=True, exist_ok=True)
    (root / "det").mkdir(parents=True, exist_ok=True)

    rot = rotation_of(video)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(fps * interval)))
    # Clips usually open and close with handling: the phone settling after the tap, a hand
    # reaching for the stop button. Those frames detect perfectly and are still worthless, so they
    # are skipped by time rather than trimmed afterwards.
    first = int(round(fps * skip_start))
    last = total - int(round(fps * skip_end))
    print(f"{vp.name}: {total} frames at {fps:.1f} fps, rotation {rot} deg, "
          f"sampling every {step} frames ({interval:.2f} s)")
    if skip_start or skip_end:
        print(f"  skipping the first {skip_start:.1f} s and last {skip_end:.1f} s: "
              f"using frames {first} to {last}")

    tag_d = cv2.aruco.getPredefinedDictionary(TAG_DICT)
    brd_d = cv2.aruco.getPredefinedDictionary(BOARD_DICT)
    params = cv2.aruco.DetectorParameters()
    tag_det = cv2.aruco.ArucoDetector(tag_d, params)
    brd_det = cv2.aruco.ArucoDetector(brd_d, params)

    n_tags, n_board, kept = 0, 0, 0
    rows = []
    for f in range(first, last, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        img = apply_rotation(img, rot)
        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale)
        t = f / fps
        name = f"{int(round(t)):05d}s_f{f:06d}"
        cv2.imwrite(str(root / "raw" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])

        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        vis = img.copy()
        found = []

        tc, ti, _ = tag_det.detectMarkers(g)
        big = []
        if ti is not None:
            for c, i in zip(tc, ti.ravel()):
                a = cv2.contourArea(c.reshape(4, 2).astype(np.float32))
                if a >= MIN_TAG_AREA:
                    big.append((c, int(i), a))
        if big:
            cv2.aruco.drawDetectedMarkers(vis, [c for c, _, _ in big],
                                          np.array([[i] for _, i, _ in big]))
            found += [f"tag{i}" for _, i, _ in big]
            n_tags += 1
        # small detections are almost always texture decoding as a marker; mark them in red
        small = [c for c, i, a in
                 (((c, int(i), cv2.contourArea(c.reshape(4, 2).astype(np.float32)))
                   for c, i in zip(tc, ti.ravel())) if ti is not None else [])
                 if a < MIN_TAG_AREA]
        for c in small:
            cv2.polylines(vis, [c.reshape(4, 2).astype(int)], True, (0, 0, 255), 2)

        bc, bi, _ = brd_det.detectMarkers(g)
        if bi is not None and len(bi) >= 4:
            cv2.aruco.drawDetectedMarkers(vis, bc, bi, (0, 200, 255))
            found.append(f"board x{len(bi)}")
            n_board += 1

        label = f"t={t:6.2f}s  f={f}  " + (", ".join(found) if found else "nothing detected")
        if small:
            label += f"  [{len(small)} rejected as too small]"
        bar = np.full((44, vis.shape[1], 3), 20, np.uint8)
        cv2.putText(bar, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8 if vis.shape[1] > 1200 else 0.5, (240, 240, 240), 2, cv2.LINE_AA)
        cv2.imwrite(str(root / "det" / f"{name}.jpg"), np.vstack([bar, vis]),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append(dict(t=round(t, 2), frame=f, tags=[i for _, i, _ in big],
                         board_markers=int(len(bi)) if bi is not None else 0,
                         rejected_small=len(small)))
        kept += 1
    cap.release()

    (root / "index.json").write_text(json.dumps(rows, indent=2))
    print(f"\n{kept} frames written to {root}/raw and {root}/det")
    print(f"  scene or object tags found in {n_tags}/{kept} frames")
    print(f"  calibration board found in  {n_board}/{kept} frames")
    seen = sorted({i for r in rows for i in r["tags"]})
    if seen:
        print(f"  tag ids seen: {seen}")
    rej = sum(r["rejected_small"] for r in rows)
    if rej:
        print(f"  {rej} small detections rejected as false positives (drawn in red)")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("video")
    a.add_argument("--interval", type=float, default=1.0, help="seconds between frames")
    a.add_argument("--scale", type=float, default=0.5)
    a.add_argument("--skip-start", type=float, default=0.0,
                   help="seconds to ignore at the start, e.g. setup or buffer")
    a.add_argument("--skip-end", type=float, default=0.0)
    a.add_argument("--out", default=None)
    args = a.parse_args()
    main(args.video, args.interval, args.scale, args.skip_start, args.skip_end,
         Path(args.out) if args.out else None)
