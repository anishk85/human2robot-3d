"""Monocular metric depth, plus the scale-alignment trick that makes the hand metric.

Monocular depth alone is only good to ~10%; monocular *hand* size is worse, because a
small-near hand and a big-far hand explain the same pixels. We remove that ambiguity by
locking hand shape across a clip and rescaling depth so the observed hand span matches the
anatomical span (VideoManip aligns a hand mesh to depth for the same reason; DPP locks MANO
shape for the same reason). We do both, since neither alone is stable on internet video.
"""
from __future__ import annotations

import numpy as np

# Wrist to middle fingertip with the hand extended, measured from the MANO neutral model
# rather than guessed. MANO's shape space spans 16.0-19.3 cm over beta_0 in [-2, 2], so this is
# the centre of the anatomical range, not an upper bound. The previous value of 0.185 was a
# guess and biased every scale estimate by about 5%.
ADULT_HAND_SPAN_M = 0.176
MANO_PALM_WIDTH_M = 0.067          # index to pinky knuckle, same source


class DepthAnythingV2Metric:
    """HF transformers metric depth. Returns depth in metres, same HxW as the frame."""

    def __init__(self, model: str = "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf",
                 device: str | None = None, fp16: bool = True):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = AutoImageProcessor.from_pretrained(model)
        self.net = AutoModelForDepthEstimation.from_pretrained(
            model, dtype=torch.float16 if (fp16 and self.device == "cuda") else torch.float32
        ).to(self.device).eval()

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        torch = self.torch
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])   # transformers rejects negative strides
        inputs = self.proc(images=rgb, return_tensors="pt").to(self.device)
        if self.net.dtype == torch.float16:
            inputs["pixel_values"] = inputs["pixel_values"].half()
        with torch.no_grad():
            out = self.net(**inputs).predicted_depth
        d = torch.nn.functional.interpolate(
            out[:, None].float(), size=bgr.shape[:2], mode="bicubic", align_corners=False
        )[0, 0].cpu().numpy()
        return d.astype(np.float32)


def intrinsics_from_focal_frac(w: int, h: int, frac: float = 0.8) -> np.ndarray:
    """Pinhole K when the video has no metadata. MoGe-2 predicts K properly; this is the fallback."""
    f = frac * w
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]], np.float32)


def unproject(uv: np.ndarray, z: np.ndarray, K: np.ndarray) -> np.ndarray:
    """(N,2) pixels + (N,) depths → (N,3) camera-frame points in metres."""
    x = (uv[:, 0] - K[0, 2]) / K[0, 0] * z
    y = (uv[:, 1] - K[1, 2]) / K[1, 1] * z
    return np.stack([x, y, z], -1).astype(np.float32)


def sample_depth(depth: np.ndarray, uv: np.ndarray, patch: int = 2) -> np.ndarray:
    """Median depth in a small patch around each landmark: robust to edge bleed."""
    h, w = depth.shape
    out = np.empty(len(uv), np.float32)
    for i, (u, v) in enumerate(uv):
        u0, v0 = int(round(u)), int(round(v))
        us, vs = slice(max(0, u0 - patch), min(w, u0 + patch + 1)), slice(max(0, v0 - patch), min(h, v0 + patch + 1))
        win = depth[vs, us]
        out[i] = np.median(win) if win.size else np.nan
    return out


def clip_scale_factor(spans_px_m: list[float]) -> float:
    """One scale per clip, from the median observed hand span vs the anatomical prior.

    `spans_px_m` are the hand spans (metres) measured after unprojecting with the raw depth.
    Returning a single factor keeps scale *consistent* over the clip, which matters far more
    for policy learning than being individually right per frame.
    """
    s = np.array([x for x in spans_px_m if np.isfinite(x) and x > 1e-3])
    if s.size < 5:
        return 1.0
    return float(ADULT_HAND_SPAN_M / np.median(s))


def build(cfg: dict):
    if cfg.get("backend", "depth_anything_v2_metric") == "depth_anything_v2_metric":
        return DepthAnythingV2Metric(cfg.get("model", "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"))
    raise ValueError(f"unknown depth backend {cfg.get('backend')}")
