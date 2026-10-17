"""Recover the camera and check it is locked, from the ArUco tag in the recorded clips.

The phone writes no focal length into the file, so it has to come from the footage. A square of
known size gives it: the two pairs of parallel edges meet at two vanishing points, and because the
square's edges are perpendicular in the world, those vanishing points are conjugate with respect to
the image of the absolute conic. With the principal point taken at the image centre that reduces to

    f^2 = -(v1 - c) . (v2 - c)

which is one focal estimate per frame, from one tag, with no calibration target rig. It is only
usable when the square is genuinely slanted; viewed fronto-parallel the vanishing points run to
infinity and the estimate degenerates, so the condition is reported alongside.

With f in hand the 180 mm tag fixes metric scale and the camera pose, and tracking the tag's corners
across frames says whether the camera was locked down or drifted, which every static-camera
assumption in this project depends on.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

TAG_MM = 180.0
DICT = cv2.aruco.DICT_4X4_50
TAG_ID = 0
MIN_AREA = 20000          # the die's pip pattern produces small spurious markers; the real tag is
                          # about 110000 px, so this separates them without being delicate


def detect(gray: np.ndarray):
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT),
                                  cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return None
    for c, i in zip(corners, ids.ravel()):
        if int(i) != TAG_ID:
            continue
        q = c.reshape(4, 2).astype(np.float64)
        if cv2.contourArea(q.astype(np.float32)) < MIN_AREA:
            continue
        return q
    return None


def line(p, q):
    return np.cross(np.append(p, 1.0), np.append(q, 1.0))


def vanishing(a, b):
    v = np.cross(a, b)
    if abs(v[2]) < 1e-9:
        return None                      # the two edges are parallel in the image: no perspective
    return v[:2] / v[2]


def focal_from_square(q: np.ndarray, c: np.ndarray):
    """Focal length from one square, plus how well conditioned that estimate is."""
    v1 = vanishing(line(q[0], q[1]), line(q[3], q[2]))
    v2 = vanishing(line(q[0], q[3]), line(q[1], q[2]))
    if v1 is None or v2 is None:
        return None, 0.0
    d = -float(np.dot(v1 - c, v2 - c))
    if d <= 0:
        return None, 0.0
    # conditioning: how far the vanishing points are, in image widths. Very distant vanishing
    # points mean a nearly fronto-parallel square and a focal estimate dominated by noise.
    cond = float(min(np.linalg.norm(v1 - c), np.linalg.norm(v2 - c)) / (2 * c[0]))
    return float(np.sqrt(d)), cond


def main(video: str, n: int, out: Path) -> None:
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, max(total - 1, 0), n).astype(int)
    rows = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, img = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        q = detect(g)
        if q is None:
            rows.append(dict(frame=int(i), ok=False))
            continue
        h, w = g.shape
        c = np.array([w / 2.0, h / 2.0])
        f, cond = focal_from_square(q, c)
        rows.append(dict(frame=int(i), ok=True, corners=q.tolist(), f=f, cond=cond))
    cap.release()

    got = [r for r in rows if r["ok"]]
    print(f"{Path(video).name}: tag found in {len(got)}/{len(rows)} sampled frames")
    if not got:
        return

    C = np.array([r["corners"] for r in got])          # n x 4 x 2
    jitter = C.std(0).mean()
    span = (C.reshape(len(C), -1).max(0) - C.reshape(len(C), -1).min(0)).mean()
    side = np.mean([np.linalg.norm(c[0] - c[1]) for c in C])
    print(f"  tag side {side:.0f} px, corner jitter {jitter:.1f} px sd, "
          f"total corner travel {span:.0f} px")
    print("  camera: " + ("locked (sub-pixel to few-pixel jitter)" if jitter < 5 else
                          "MOVED - the static-camera assumption does not hold"))

    fs = np.array([r["f"] for r in got if r["f"]])
    cond = np.array([r["cond"] for r in got if r["f"]])
    good = fs[cond < 6] if (cond < 6).any() else fs
    if len(fs):
        print(f"  focal from the square: median {np.median(fs):.0f} px over {len(fs)} frames, "
              f"iqr {np.percentile(fs,75)-np.percentile(fs,25):.0f}")
        print(f"  well-conditioned subset ({len(good)} frames): median {np.median(good):.0f} px")
        h, w = cv2.VideoCapture(video).read()[1].shape[:2] if False else (0, 0)
    # metric check: with the median focal, how far away does the 180 mm tag sit?
    f = float(np.median(good))
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, got[len(got) // 2]["frame"])
    img = cap.read()[1]
    cap.release()
    h, w = img.shape[:2]
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], float)
    obj = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], float) * (TAG_MM / 2000.0)
    q = np.array(got[len(got) // 2]["corners"], np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, q, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if ok:
        print(f"  with f={f:.0f} px the 180 mm tag sits {float(np.linalg.norm(tvec))*100:.1f} cm "
              f"from the camera")
    out.write_text(json.dumps(dict(video=video, f=f, K=K.tolist(), rows=rows), indent=2))
    print(f"  wrote {out}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("video")
    a.add_argument("--n", type=int, default=40)
    a.add_argument("--out", default=None)
    args = a.parse_args()
    o = Path(args.out or f"../data/own/{Path(args.video).stem}_calib.json")
    o.parent.mkdir(parents=True, exist_ok=True)
    main(args.video, args.n, o)
