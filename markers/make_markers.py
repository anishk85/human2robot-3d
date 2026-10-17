"""Printable calibration and tracking targets on A4, at sizes you can verify with a ruler.

Four pages, each fixing something measured in this project.

Pages 1-2, scene tags at 150 mm. These give metric scale and camera pose. Two of them, at a measured
offset, give a second estimate and so a direct error signal rather than a number to be trusted.

Page 3, a ChArUco calibration board. The focal length currently comes from the vanishing points of a
single square, which assumes the principal point sits at the image centre and that there is no lens
distortion. Neither is exactly true of a phone camera, and neither is checkable from one square. A
ChArUco board waved through a dozen poses gives fx, fy, cx, cy and the distortion coefficients from
`cv2.calibrateCamera`, which replaces both assumptions with measurements. It uses DICT_5X5_100
precisely so its markers can never be confused with the 4x4 scene or object tags.

Page 4, small object tags at 40 mm. Our own recordings have no object-pose ground truth at all,
which is why every object number in the project comes from HO-Cap. Sticking one of these to an
object makes its 6D pose measurable in our own clips, so the tabletop fit can finally be scored on
the footage it will actually run on.

Printers rescale silently, so every page carries a 100 mm ruler drawn from the same geometry as the
targets. Measure it; if it is not 100 mm, the ratio is your correction factor.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DPI = 300
MM = DPI / 25.4
A4 = (int(210 * MM), int(297 * MM))

SCENE_MM, SCENE_IDS = 150.0, (0, 1)
OBJ_MM, OBJ_IDS = 40.0, (10, 11, 12, 13, 14, 15)
DICT4 = cv2.aruco.DICT_4X4_50            # scene + object tags
DICT5 = cv2.aruco.DICT_5X5_100           # calibration board only, so it can never be confused
CH_COLS, CH_ROWS = 6, 8
CH_SQ_MM, CH_MK_MM = 25.0, 18.0


def mm(x: float) -> int:
    return int(round(x * MM))


def font(size: int):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def ruler(dr, x: int, y: int, f) -> None:
    """A 100 mm reference drawn from the same millimetre geometry as the target above it."""
    rl = mm(100.0)
    dr.line([(x, y), (x + rl, y)], fill=0, width=mm(0.5))
    for i in range(11):
        tx = x + mm(10.0 * i)
        long = (i % 5 == 0)
        dr.line([(tx, y), (tx, y + mm(5 if long else 3))], fill=0, width=mm(0.4))
        if long:
            dr.text((tx - mm(3), y + mm(6)), f"{i*10}", font=f, fill=0)
    dr.text((x + rl + mm(6), y - mm(2)), "<- exactly 100 mm if printed at 100%", font=f, fill=0)


def blank():
    pg = Image.new("L", A4, 255)
    return pg, ImageDraw.Draw(pg), font(mm(5)), font(mm(3.6))


def scene_page(marker_id: int) -> Image.Image:
    d = cv2.aruco.getPredefinedDictionary(DICT4)
    side = mm(SCENE_MM)
    pg, dr, fb, fs = blank()
    x0, y0 = (A4[0] - side) // 2, mm(30)
    pg.paste(Image.fromarray(cv2.aruco.generateImageMarker(d, marker_id, side)), (x0, y0))
    dr.text((x0, mm(14)), f"SCENE TAG   DICT_4X4_50   id = {marker_id}", font=fb, fill=0)
    y = y0 + side + mm(12)
    dr.text((x0, y), f"Black square outer edge = {SCENE_MM:.0f}.0 mm", font=fb, fill=0)
    dr.text((x0, y + mm(9)), "Print at 100% / Actual size. Never 'fit to page'.", font=fs, fill=0)
    dr.text((x0, y + mm(15)), "Mount flat and rigid. Keep angled to the camera, not square-on.",
            font=fs, fill=0)
    ruler(dr, x0, y + mm(30), fs)
    return pg.convert("RGB")


def charuco_page() -> Image.Image:
    d = cv2.aruco.getPredefinedDictionary(DICT5)
    board = cv2.aruco.CharucoBoard((CH_COLS, CH_ROWS), CH_SQ_MM / 1000.0,
                                   CH_MK_MM / 1000.0, d)
    w, h = mm(CH_COLS * CH_SQ_MM), mm(CH_ROWS * CH_SQ_MM)
    img = board.generateImage((w, h))
    pg, dr, fb, fs = blank()
    x0, y0 = (A4[0] - w) // 2, mm(28)
    pg.paste(Image.fromarray(img), (x0, y0))
    dr.text((x0, mm(12)), "CALIBRATION BOARD   ChArUco   DICT_5X5_100", font=fb, fill=0)
    y = y0 + h + mm(10)
    dr.text((x0, y), f"{CH_COLS} x {CH_ROWS} squares, square = {CH_SQ_MM:.0f} mm, "
                     f"marker = {CH_MK_MM:.0f} mm", font=fb, fill=0)
    dr.text((x0, y + mm(9)),
            "Use for cv2.calibrateCamera: gives fx, fy, cx, cy AND lens distortion,", font=fs, fill=0)
    dr.text((x0, y + mm(15)),
            "replacing the single-square focal estimate and its zero-distortion assumption.",
            font=fs, fill=0)
    dr.text((x0, y + mm(21)),
            "Capture ~15 views: vary tilt and distance, fill different parts of the frame.",
            font=fs, fill=0)
    ruler(dr, x0, y + mm(34), fs)
    return pg.convert("RGB")


def object_page() -> Image.Image:
    d = cv2.aruco.getPredefinedDictionary(DICT4)
    side, quiet = mm(OBJ_MM), mm(8)
    pg, dr, fb, fs = blank()
    dr.text((mm(15), mm(12)), f"OBJECT TAGS   DICT_4X4_50   ids {OBJ_IDS[0]}-{OBJ_IDS[-1]}",
            font=fb, fill=0)
    dr.text((mm(15), mm(21)), f"Black square outer edge = {OBJ_MM:.0f}.0 mm. "
                              f"Cut on the grey lines and stick one per object.", font=fs, fill=0)
    cell = side + 2 * quiet
    for k, i in enumerate(OBJ_IDS):
        cx = mm(20) + (k % 2) * (cell + mm(20))
        cy = mm(35) + (k // 2) * (cell + mm(14))
        dr.rectangle([cx, cy, cx + cell, cy + cell], outline=180, width=mm(0.4))
        pg.paste(Image.fromarray(cv2.aruco.generateImageMarker(d, i, side)),
                 (cx + quiet, cy + quiet))
        dr.text((cx, cy + cell + mm(2)), f"id {i}", font=fs, fill=0)
    ruler(dr, mm(20), mm(35) + 3 * (cell + mm(14)) + mm(6), fs)
    return pg.convert("RGB")


pages = [scene_page(i) for i in SCENE_IDS] + [charuco_page(), object_page()]
out = "markers/aruco_targets_A4.pdf"
pages[0].save(out, "PDF", resolution=DPI, save_all=True, append_images=pages[1:])
print(f"wrote {out}  ({len(pages)} pages, A4 at {DPI} dpi)\n")

for name, dict_id, expect, page in (
        ("scene 0", DICT4, {0}, pages[0]), ("scene 1", DICT4, {1}, pages[1]),
        ("charuco", DICT5, None, pages[2]), ("objects", DICT4, set(OBJ_IDS), pages[3])):
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dict_id),
                                  cv2.aruco.DetectorParameters())
    g = cv2.cvtColor(np.array(page), cv2.COLOR_RGB2GRAY)
    c, ids, _ = det.detectMarkers(g)
    found = set(int(x) for x in ids.ravel()) if ids is not None else set()
    if expect is None:
        print(f"  {name:8}: {len(found)} markers decoded")
    else:
        side_px = float(np.linalg.norm(c[0].reshape(4, 2)[0] - c[0].reshape(4, 2)[1]))
        ok = "ok" if found == expect else f"MISMATCH got {sorted(found)}"
        print(f"  {name:8}: {ok}, side {side_px/MM:.1f} mm")

# the scene and object tags share a dictionary, so confirm the id ranges cannot collide
print(f"\n  id allocation: scene {SCENE_IDS}, objects {OBJ_IDS}, "
      f"calibration board in a separate dictionary")
