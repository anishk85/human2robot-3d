"""Depth Anything 3, and an honest check of it against real sensor depth.

DA3 matters to us for two reasons beyond being newer. It predicts camera **intrinsics** as well
as depth, which is the quantity whose absence created the z/f coupling that has limited every
monocular estimate in this project, and it is trained for multi-view geometry, which is the
setup our rig will have.

None of that is worth anything unless the depth is actually right, and HO-Cap ships real
RealSense depth for the same frames. So this module runs DA3 and compares it against the sensor,
in the hand region specifically, because errors averaged over a whole image say nothing about
the surface we care about.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch


LOCAL_DA3 = Path(__file__).resolve().parents[1] / "models" / "da3"


class DA3:
    def __init__(self, model_id: str | None = None, device: str | None = None):
        from depth_anything_3.api import DepthAnything3
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        # Prefer the weights already on disk. Passing the hub id instead makes every run contact
        # huggingface, which on this machine stalls on the Xet backend rather than failing.
        src = model_id or (str(LOCAL_DA3) if (LOCAL_DA3 / "config.json").exists()
                           else "depth-anything/da3-large")
        self.model = DepthAnything3.from_pretrained(src).to(device=self.device)

    def __call__(self, images: list[np.ndarray] | np.ndarray):
        """Run on one image or a set of views. Returns depth, confidence and intrinsics."""
        if isinstance(images, np.ndarray):
            images = [images]
        rgb = [im[:, :, ::-1] if im.ndim == 3 else im for im in images]
        with torch.no_grad():
            pred = self.model.inference(rgb)
        return dict(depth=np.asarray(pred.depth), conf=np.asarray(pred.conf),
                    intrinsics=np.asarray(pred.intrinsics),
                    extrinsics=np.asarray(pred.extrinsics))


def align_scale(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Least-squares scale and shift taking predicted depth onto reference depth.

    Monocular depth is only determined up to an affine transform unless the model is metric, so
    comparing raw values would measure the convention rather than the geometry. Fitting scale and
    shift on valid pixels isolates the part we actually care about: whether the *shape* of the
    surface is right.
    """
    p, r = pred[mask].ravel(), ref[mask].ravel()
    A = np.stack([p, np.ones_like(p)], 1)
    sol, *_ = np.linalg.lstsq(A, r, rcond=None)
    return float(sol[0]), float(sol[1])


def compare(pred: np.ndarray, sensor_mm: np.ndarray, hand_uv: np.ndarray | None = None,
            radius_px: int = 60) -> dict:
    """Compare predicted depth against sensor depth, overall and in the hand region."""
    ref = sensor_mm.astype(np.float32) / 1000.0
    valid = (ref > 0.1) & (ref < 3.0) & np.isfinite(pred)
    if valid.sum() < 100:
        return {}
    s, b = align_scale(pred, ref, valid)
    aligned = pred * s + b
    err = np.abs(aligned - ref)

    out = {"scale": s, "shift": b,
           "whole_image_mae_mm": float(err[valid].mean() * 1000),
           "whole_image_median_mm": float(np.median(err[valid]) * 1000)}

    if hand_uv is not None:
        h, w = ref.shape
        c = hand_uv.mean(0)
        yy, xx = np.mgrid[0:h, 0:w]
        near = ((xx - c[0]) ** 2 + (yy - c[1]) ** 2) <= radius_px ** 2
        m = near & valid
        if m.sum() > 50:
            out["hand_region_mae_mm"] = float(err[m].mean() * 1000)
            out["hand_region_median_mm"] = float(np.median(err[m]) * 1000)
            out["hand_depth_sensor_m"] = float(np.median(ref[m]))
            out["hand_depth_pred_m"] = float(np.median(aligned[m]))
    return out


def to_pointcloud(depth_m: np.ndarray, K: np.ndarray, rgb: np.ndarray | None = None,
                  stride: int = 2, max_depth: float = 3.0):
    """Unproject a depth map into a point cloud, optionally coloured."""
    h, w = depth_m.shape
    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    z = depth_m[vs, us]
    ok = np.isfinite(z) & (z > 0.05) & (z < max_depth)
    x = (us[ok] - K[0, 2]) / K[0, 0] * z[ok]
    y = (vs[ok] - K[1, 2]) / K[1, 1] * z[ok]
    pts = np.stack([x, y, z[ok]], -1).astype(np.float32)
    cols = rgb[vs, us][ok] if rgb is not None else None
    return pts, cols
