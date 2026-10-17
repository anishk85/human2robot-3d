"""
Build the display keep-mask from SAM 2's desk segmentation.

Three prompt-based trackers were tried -- desk, arm, object -- and only the
desk one worked. Measured over 150 frames: desk 36% coverage and never empty,
while the "arm" tracker on the flask take returned 38.5%, which is the desk
again, and the object tracker collapsed to 0.7% and went empty on 12 frames.
The cause is shared: light wood sits inside the YCrCb skin gamut, so the
skin-blob heuristic that seeds the arm points at the table, and a point prompt
on the object's fiducial segments the sticker rather than the object.

So stop prompting for them. Anything resting on or held above the desk
OCCLUDES it, which punches a hole in the desk mask -- filling those holes
recovers the arm, the object and the tags with no prompt, no heuristic and no
per-take tuning. The verified per-frame object masks are unioned in on top,
which covers the object once it is lifted clear of the desk outline.
"""
from __future__ import annotations

import cv2
import numpy as np

SRC_START, SRC_EVERY, OBJ_EVERY = 60, 3, 10     # extraction and mask cadences


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Mask plus every region fully enclosed by it."""
    m = (mask > 0).astype(np.uint8)
    h, w = m.shape
    ff = m.copy()
    pad = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, pad, (0, 0), 1)           # everything reachable from outside
    return (m | (1 - ff)).astype(bool)


def object_mask_for(objz, take: str, extracted_idx: int, shape):
    """Nearest available per-frame object mask, resized to the display shape."""
    src = SRC_START + SRC_EVERY * extracted_idx
    key = f"{take}|{int(round(src / OBJ_EVERY) * OBJ_EVERY):06d}"
    if key not in objz.files:
        return None
    s = tuple(objz[key + "|shape"])
    m = np.unpackbits(objz[key])[:s[0] * s[1]].reshape(s).astype(np.uint8)
    return cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0


def arm_from_skin(bgr, inside: np.ndarray, frac=0.25) -> np.ndarray:
    """
    Skin-coloured components that lie mostly over the desk.

    Plain skin detection is useless on its own here -- light wood and the bed
    linen both land inside the YCrCb skin gamut, which is what sent the SAM
    arm prompt onto the table. But the FORearm is the only skin-coloured thing
    that sits mostly on the desk, so requiring a component to overlap the desk
    region separates it from both. The desk itself is already being kept, so
    wood matching here costs nothing.
    """
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    m = cv2.inRange(ycrcb, (0, 135, 85), (255, 180, 135))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    out = np.zeros(m.shape, bool)
    for j in range(1, n):
        if stats[j, cv2.CC_STAT_AREA] < 1500:
            continue
        c = lab == j
        if (c & inside).sum() >= frac * c.sum():
            out |= c
    return out


def build(keepz, objz, take: str, idx: int, bgr=None, feather=31, dilate=9):
    """Desk (holes filled) + object, as a soft mask in [0, 1]."""
    shape = tuple(keepz["shape"])
    desk = np.unpackbits(keepz[f"o1_{idx:05d}"])[:shape[0] * shape[1]].reshape(shape) > 0
    keep = fill_holes(desk)
    om = object_mask_for(objz, take, idx, shape)
    if om is not None:
        keep |= om
    if bgr is not None:
        # The arm runs from over the desk out past its near edge, so it is not
        # an enclosed hole and fill_holes never recovers it.
        keep |= arm_from_skin(bgr, keep)
    if dilate:
        keep = cv2.dilate(keep.astype(np.uint8), np.ones((dilate, dilate), np.uint8)) > 0
    return cv2.GaussianBlur(keep.astype(np.float32), (feather, feather), 0)
