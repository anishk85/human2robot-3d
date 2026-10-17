"""Pluggable per-frame 3D hand backends.

All backends return the same record so the rest of the pipeline never changes:

    HandFrame(
        ok        : bool
        uv        : (21,2) float32   landmarks in pixels
        xyz_local : (21,3) float32   metric-ish landmarks, wrist at origin, camera-aligned axes
        score     : float
        handedness: "Left" | "Right"
    )

`mediapipe` runs on CPU today with no model licence. `wilor` is the paper-path backend
(ViT-H MANO regressor, needs MANO weights); its class mirrors the same interface so
swapping is a one-line config change.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# MediaPipe hand topology: 21 landmarks.
WRIST = 0
THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP = 4, 8, 12, 16, 20
INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP = 5, 9, 13, 17
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9),
         (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
         (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


@dataclass
class HandFrame:
    ok: bool
    uv: np.ndarray | None = None
    xyz_local: np.ndarray | None = None
    score: float = 0.0
    handedness: str = ""
    kconf: np.ndarray | None = None      # (21,) per-landmark confidence, when the backend gives it

    @staticmethod
    def empty() -> "HandFrame":
        return HandFrame(False)


class MediaPipeHand:
    """MediaPipe Tasks HandLandmarker (VIDEO mode) — CPU, no MANO licence needed.

    It returns both image-space landmarks and wrist-centred *world* landmarks in metres. We
    use the world landmarks for shape and orientation, and the image landmarks to look up
    depth, which is what turns a wrist-relative hand into an absolutely positioned one.
    """

    MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                 "hand_landmarker/float16/1/hand_landmarker.task")

    def __init__(self, min_conf: float = 0.5, prefer: str = "Right",
                 model_path: str | None = None, num_hands: int = 2, mode: str = "video"):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import (HandLandmarker, HandLandmarkerOptions,
                                                   RunningMode)
        self._mp = mp
        self.prefer = prefer
        self.mode = mode                     # "video" tracks across frames; "image" for stills
        self._t_ms = -1                      # last timestamp handed to MediaPipe
        path = model_path or self._ensure_model()
        self.det = HandLandmarker.create_from_options(HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=path),
            running_mode=RunningMode.VIDEO if mode == "video" else RunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=min_conf,
            min_hand_presence_confidence=min_conf,
            min_tracking_confidence=min_conf,
        ))

    @classmethod
    def _ensure_model(cls) -> str:
        from pathlib import Path
        import urllib.request
        dst = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            print("downloading hand_landmarker.task ...")
            urllib.request.urlretrieve(cls.MODEL_URL, dst)
        return str(dst)

    def __call__(self, bgr: np.ndarray, t_ms: int | None = None) -> HandFrame:
        import mediapipe as mp
        h, w = bgr.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(bgr[:, :, ::-1]))
        if self.mode == "image":
            res = self.det.detect(image)
        else:
            # VIDEO mode rejects a repeated or out-of-order timestamp, which would otherwise
            # abort a whole clip; clamp to strictly increasing.
            t = self._t_ms + 33 if t_ms is None else int(t_ms)
            t = max(t, self._t_ms + 1)
            self._t_ms = t
            res = self.det.detect_for_video(image, t)
        if not res.hand_landmarks:
            return HandFrame.empty()

        # pick the preferred hand, else the most confident one
        idx, best = 0, -1.0
        for i, cat in enumerate(res.handedness):
            c = cat[0]
            score = c.score + (0.5 if c.category_name == self.prefer else 0.0)
            if score > best:
                idx, best = i, score

        lm = res.hand_landmarks[idx]
        uv = np.array([[p.x * w, p.y * h] for p in lm], np.float32)
        if res.hand_world_landmarks:
            wl = res.hand_world_landmarks[idx]
            xyz = np.array([[p.x, p.y, p.z] for p in wl], np.float32)
        else:
            xyz = np.array([[p.x, p.y, p.z] for p in lm], np.float32)
        xyz = xyz - xyz[WRIST]
        c = res.handedness[idx][0]
        return HandFrame(True, uv, xyz, float(c.score), c.category_name)


class WiLoRDetectorHand:
    """WiLoR's hand detector, used as a landmark source. No MANO, no licence gate.

    WiLoR ships a YOLO-pose detector that emits 21 hand keypoints with per-keypoint confidence
    alongside the box and a left/right class. The full WiLoR pipeline then refines these with a
    ViT that regresses MANO parameters, and *that* stage needs the licence-gated MANO model —
    but the detector's keypoints are already a large improvement here. Measured against
    MediaPipe on three TASTE-Rob clips it tracked 64% vs 51%, 76% vs 34% and 59% vs 29% of
    frames, at mean keypoint confidence 0.96-0.99.

    Landmark order matches MediaPipe's, so it is a drop-in. There are no 3D landmarks, so
    `xyz_local` is None and downstream code derives 3D from the metric depth map instead, which
    is preferable anyway: those points are real measurements rather than a learned prior.
    """

    def __init__(self, weights: str, conf: float = 0.25, prefer: str = "right",
                 min_mean_kconf: float = 0.5, device: str | None = None, imgsz: int = 640,
                 track_weight: float = 2.0, max_jump_frac: float = 0.25):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf, self.prefer = conf, prefer.lower()
        self.min_mean_kconf = min_mean_kconf
        self.imgsz = imgsz
        self.device = device
        self.track_weight = track_weight        # how strongly to prefer the previously tracked hand
        self.max_jump_frac = max_jump_frac
        self._prev_centre: np.ndarray | None = None

    def __call__(self, bgr: np.ndarray, t_ms: int | None = None) -> HandFrame:
        kw = dict(verbose=False, conf=self.conf, imgsz=self.imgsz)
        if self.device:
            kw["device"] = self.device
        res = self.model(bgr, **kw)[0]
        if res.keypoints is None or len(res.boxes) == 0:
            return HandFrame.empty()

        # Choose which hand to follow. Class preference alone is not enough: with two hands in
        # frame the "right" label can switch between them from frame to frame, the TCP teleports,
        # and the downstream velocity filter then discards the frames as impossible motion. On one
        # clip that cost 26 of 73 detected frames. Continuity with the previously tracked hand
        # therefore dominates the score.
        names = res.names
        w = bgr.shape[1]
        best, best_score = None, -1.0
        for i, box in enumerate(res.boxes):
            label = str(names.get(int(box.cls), "")).lower()
            score = float(box.conf) + (0.5 if label == self.prefer else 0.0)
            if self._prev_centre is not None:
                centre = res.keypoints.xy[i].cpu().numpy().mean(0)
                dist = float(np.linalg.norm(centre - self._prev_centre)) / w
                score += self.track_weight * max(0.0, 1.0 - dist / self.max_jump_frac)
            if score > best_score:
                best, best_score = i, score
        if best is None:
            return HandFrame.empty()

        uv = res.keypoints.xy[best].cpu().numpy().astype(np.float32)
        kconf = (res.keypoints.conf[best].cpu().numpy().astype(np.float32)
                 if res.keypoints.conf is not None else np.ones(21, np.float32))
        if uv.shape != (21, 2) or float(kconf.mean()) < self.min_mean_kconf:
            self._prev_centre = None
            return HandFrame.empty()
        self._prev_centre = uv.mean(0)
        label = str(names.get(int(res.boxes[best].cls), "")).capitalize()
        return HandFrame(True, uv, None, float(res.boxes[best].conf), label, kconf)


def build(cfg: dict):
    name = cfg.get("backend", "mediapipe")
    if name == "mediapipe":
        return MediaPipeHand(min_conf=cfg.get("min_conf", 0.5), mode=cfg.get("mode", "video"))
    if name == "mediapipe_crop":
        return CropRefinedHand(min_conf=cfg.get("min_conf", 0.3),
                               expand=cfg.get("crop_expand", 2.2),
                               crop_size=cfg.get("crop_size", 384),
                               min_palm_frac=cfg.get("min_palm_frac", 0.035),
                               confirm_frames=cfg.get("confirm_frames", 3),
                               tta_scales=tuple(cfg.get("tta_scales", ()) or ()))
    if name == "wilor_det":
        return WiLoRDetectorHand(cfg.get("weights", "../models/wilor_detector.pt"),
                                 conf=cfg.get("det_conf", 0.25),
                                 min_mean_kconf=cfg.get("min_mean_kconf", 0.5),
                                 imgsz=cfg.get("imgsz", 640),
                                 track_weight=cfg.get("track_weight", 2.0))
    raise ValueError(f"unknown hand backend {name}")


class CropRefinedHand:
    """Detect on the full frame, then re-detect inside a crop around the hand.

    On wide kitchen shots the hand covers 0.4-2% of the pixels, which is far too few for the
    landmark model to place fingertips reliably. Cropping to the hand and re-running at the
    model's native resolution is the same detect-then-reconstruct split WiLoR uses, and it
    costs one extra forward pass per frame on CPU.

    The returned `uv` is always in full-frame pixel coordinates, so callers are unaffected.
    """

    def __init__(self, min_conf: float = 0.3, prefer: str = "Right", expand: float = 2.2,
                 crop_size: int = 384, reacquire_every: int = 15,
                 min_palm_frac: float = 0.035, confirm_frames: int = 3,
                 max_jump_frac: float = 0.25, tta_scales: tuple[int, ...] = ()):
        self.full = MediaPipeHand(min_conf=min_conf, prefer=prefer, mode="video")
        self.crop = MediaPipeHand(min_conf=max(0.2, min_conf - 0.1), prefer=prefer, mode="image")
        self.expand, self.crop_size, self.reacquire_every = expand, crop_size, reacquire_every
        self.min_palm_frac = min_palm_frac      # palm width as a fraction of image width
        self.confirm_frames = confirm_frames    # detections needed before a new track is trusted
        self.max_jump_frac = max_jump_frac
        self.tta_scales = tuple(tta_scales)     # empty = single-scale
        self._bbox: tuple[int, int, int, int] | None = None   # last good crop window
        self._since = 0
        self._pending = 0                       # consecutive plausible frames so far
        self._last_centre: np.ndarray | None = None

    def _plausible(self, hf: HandFrame, shape: tuple[int, int]) -> bool:
        """Reject detections too small to be a real hand at this resolution.

        The landmark model happily fires on hand-shaped clutter — on one kitchen clip it locked
        onto a small ornament on the counter for the first fifty frames and produced a perfectly
        smooth, entirely fictional trajectory two metres from the work surface. A size floor
        removes that whole failure class, since a hand doing a manipulation task in frame is
        never a few dozen pixels across.
        """
        w = shape[1]
        palm = float(np.linalg.norm(hf.uv[INDEX_MCP] - hf.uv[PINKY_MCP]))
        return palm >= self.min_palm_frac * w

    def _confirm(self, hf: HandFrame, shape: tuple[int, int]) -> HandFrame:
        """Require a few consistent frames before trusting a freshly acquired hand."""
        centre = hf.uv.mean(0)
        jumped = (self._last_centre is not None
                  and np.linalg.norm(centre - self._last_centre) > self.max_jump_frac * shape[1])
        if jumped or self._pending < self.confirm_frames:
            self._pending = 1 if jumped else self._pending + 1
            self._last_centre = centre
            if self._pending < self.confirm_frames:
                return HandFrame.empty()
        self._last_centre = centre
        return hf

    @staticmethod
    def _bbox_from_uv(uv: np.ndarray, shape: tuple[int, int], expand: float) -> tuple[int, int, int, int]:
        h, w = shape
        c = uv.mean(0)
        half = max((uv.max(0) - uv.min(0)).max(), 40.0) * expand / 2
        x0, y0 = int(max(0, c[0] - half)), int(max(0, c[1] - half))
        x1, y1 = int(min(w, c[0] + half)), int(min(h, c[1] + half))
        return x0, y0, x1, y1

    def _detect_at(self, bgr: np.ndarray, box: tuple[int, int, int, int],
                   crop_size: int) -> HandFrame:
        import cv2
        x0, y0, x1, y1 = box
        if x1 - x0 < 16 or y1 - y0 < 16:
            return HandFrame.empty()
        patch = bgr[y0:y1, x0:x1]
        s = crop_size / max(patch.shape[:2])
        if s > 1.0:
            patch = cv2.resize(patch, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        else:
            s = 1.0
        hf = self.crop(patch)
        if not hf.ok:
            return HandFrame.empty()
        hf.uv = (hf.uv / s + np.array([x0, y0], np.float32)).astype(np.float32)
        return hf

    def _detect_in(self, bgr: np.ndarray, box: tuple[int, int, int, int]) -> HandFrame:
        """Detect in the crop, optionally fusing several crop resolutions.

        The landmark model is not scale invariant: the same hand resampled to 320 or 460 pixels
        gives slightly different landmarks. Averaging those estimates is free variance
        reduction at inference time, which is worth trying because the jitter we measured is a
        whole-hand wobble rather than an error concentrated in one finger. Median rather than
        mean, so one failed scale cannot drag the result.
        """
        if not self.tta_scales:
            return self._detect_at(bgr, box, self.crop_size)
        frames = [self._detect_at(bgr, box, cs) for cs in self.tta_scales]
        good = [f for f in frames if f.ok]
        if not good:
            return HandFrame.empty()
        if len(good) == 1:
            return good[0]
        uv = np.median(np.stack([f.uv for f in good]), 0).astype(np.float32)
        xyz = np.median(np.stack([f.xyz_local for f in good]), 0).astype(np.float32)
        best = max(good, key=lambda f: f.score)
        return HandFrame(True, uv, xyz, best.score, best.handedness)

    def __call__(self, bgr: np.ndarray, t_ms: int | None = None) -> HandFrame:
        # follow the previous crop while it keeps working; re-acquire on the full frame
        # periodically so the hand can be picked up again after leaving and returning
        shape = bgr.shape[:2]
        if self._bbox is not None and self._since < self.reacquire_every:
            hf = self._detect_in(bgr, self._bbox)
            if hf.ok and self._plausible(hf, shape):
                self._since += 1
                self._bbox = self._bbox_from_uv(hf.uv, shape, self.expand)
                return self._confirm(hf, shape)

        coarse = self.full(bgr, t_ms)
        self._since = 0
        if not coarse.ok:
            self._bbox, self._pending, self._last_centre = None, 0, None
            return coarse
        box = self._bbox_from_uv(coarse.uv, shape, self.expand)
        fine = self._detect_in(bgr, box)
        hf = fine if fine.ok else coarse
        if not self._plausible(hf, shape):
            self._bbox, self._pending, self._last_centre = None, 0, None
            return HandFrame.empty()
        self._bbox = box
        return self._confirm(hf, shape)
