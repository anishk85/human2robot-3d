"""WiLoR-full: the ViT that regresses MANO parameters, not just the detector's 2D keypoints.

The detector we have been using is only WiLoR's first stage. The second stage takes the cropped
hand and predicts MANO pose, shape and a weak-perspective camera, from which 3D joints follow
directly. That matters because the HO-3D evaluation showed our failure is not detection but
*lifting*: unprojecting 2D keypoints through a monocular depth map gave 147 mm absolute error.
A model that regresses 3D structure directly avoids that path entirely.

Runs the official repo's model with our own converted MANO, so nothing licence-gated is
redistributed and the weights are the authors' published checkpoint.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

WILOR_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "WiLoR"


def _ensure_path() -> None:
    if str(WILOR_ROOT) not in sys.path:
        sys.path.insert(0, str(WILOR_ROOT))
    _stub_renderers()


def _stub_renderers() -> None:
    """Satisfy imports for the repo's mesh visualisation, which we never call.

    wilor.utils imports pyrender at module load, and pyrender drags in a headless OpenGL stack
    that is irrelevant to inference. Registering empty modules keeps the dependency surface to
    what the maths actually needs.
    """
    import types

    class _Any:
        def __init__(self, *a, **k):
            pass

        def __call__(self, *a, **k):
            return self

    def _make(name):
        mod = types.ModuleType(name)
        mod.__file__ = f"<stub {name}>"
        # Only non-dunder lookups are stubbed. Intercepting dunders breaks inspect, which walks
        # module attributes such as __file__ while building tracebacks.
        mod.__getattr__ = lambda attr: (_Any if not attr.startswith("__")
                                        else (_ for _ in ()).throw(AttributeError(attr)))
        return mod

    for name in ("pyrender", "trimesh"):
        if name not in sys.modules:
            sys.modules[name] = _make(name)


class WiLoRFull:
    """Detector plus MANO regressor. Returns 21 joints in the hand's own camera frame."""

    def __init__(self, ckpt: str | None = None, cfg: str | None = None,
                 detector: str | None = None, device: str | None = None,
                 rescale_factor: float = 2.5):
        _ensure_path()
        import yacs.config
        from wilor.models import WiLoR

        from wilor.configs import get_config

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        root = WILOR_ROOT
        cfg_path = cfg or str(root / "pretrained_models" / "model_config.yaml")
        ckpt_path = ckpt or str(Path(__file__).resolve().parents[1] / "models" / "wilor_final.ckpt")

        model_cfg = get_config(cfg_path, update_cachedir=True)
        model_cfg.defrost()
        if "vit" in model_cfg.MODEL.BACKBONE.TYPE and "BBOX_SHAPE" not in model_cfg.MODEL:
            model_cfg.MODEL.BBOX_SHAPE = [192, 256]
        model_cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS", None)
        # point MANO at our converted .npz: smplx reads npz natively, which avoids chumpy
        model_cfg.MANO.DATA_DIR = str(root / "mano_data") + "/"
        model_cfg.MANO.MODEL_PATH = str(root / "mano_data") + "/"
        model_cfg.MANO.MEAN_PARAMS = str(root / "mano_data" / "mano_mean_params.npz")
        model_cfg.MANO.EXT = "npz"
        model_cfg.freeze()

        self.model = WiLoR.load_from_checkpoint(ckpt_path, strict=False, cfg=model_cfg,
                                                init_renderer=False)
        self.model.eval().to(self.device)
        self.cfg = model_cfg
        self.img_size = model_cfg.MODEL.IMAGE_SIZE
        self.mean = 255.0 * np.array(model_cfg.MODEL.IMAGE_MEAN)
        self.std = 255.0 * np.array(model_cfg.MODEL.IMAGE_STD)
        self.rescale_factor = rescale_factor

        from ultralytics import YOLO
        det_path = detector or str(Path(__file__).resolve().parents[1] / "models" / "wilor_detector.pt")
        self.detector = YOLO(det_path)

    def _crop(self, img: np.ndarray, box: np.ndarray, flip: bool = False
              ) -> tuple[torch.Tensor, np.ndarray, float]:
        """Square crop around the box, resized to the network input, normalised.

        The network models a right hand only. A left hand is therefore mirrored on the way in and
        its prediction mirrored back on the way out, which is what the official pipeline does via
        `flip = right == 0` in its dataset and `joints[:,0] *= (2*is_right-1)` after inference.
        Skipping this does not fail loudly: the model happily returns a plausible right hand for a
        left-hand image, and the error only shows up as a large, unexplained metric.
        """
        from wilor.datasets.utils import expand_to_aspect_ratio
        centre = (box[2:4] + box[0:2]) / 2.0
        scale = self.rescale_factor * (box[2:4] - box[0:2]) / 200.0
        size = expand_to_aspect_ratio(scale * 200, target_aspect_ratio=self.cfg.MODEL.BBOX_SHAPE).max()

        half = size / 2.0
        x0, y0 = centre[0] - half, centre[1] - half
        M = np.array([[self.img_size / size, 0, -x0 * self.img_size / size],
                      [0, self.img_size / size, -y0 * self.img_size / size]], np.float32)
        patch = cv2.warpAffine(img, M, (self.img_size, self.img_size), flags=cv2.INTER_LINEAR)
        if flip:
            patch = patch[:, ::-1]
        rgb = patch[:, :, ::-1].astype(np.float32)
        # mean/std come from the config as float64; keep the result float32 or the conv layers
        # receive a double tensor and refuse it
        rgb = ((rgb - self.mean) / self.std).astype(np.float32)
        t = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))[None]
        return t, centre, float(size)

    @torch.no_grad()
    def __call__(self, img: np.ndarray, box: np.ndarray | None = None,
                 focal: float | None = None, is_right: bool | None = None) -> dict | None:
        """Return joints in metres in the camera frame, plus MANO parameters."""
        if box is None:
            res = self.detector(img, verbose=False, conf=0.2)[0]
            if len(res.boxes) == 0:
                return None
            names = res.names
            want = None
            if is_right is not None:
                want = [i for i in range(len(res.boxes))
                        if (str(names.get(int(res.boxes.cls[i]), "")).lower() == "right") == is_right]
            pool = want if want else list(range(len(res.boxes)))
            k = pool[int(np.argmax(res.boxes.conf.cpu().numpy()[pool]))]
            box = res.boxes.xyxy[k].cpu().numpy()
            if is_right is None:
                is_right = str(names.get(int(res.boxes.cls[k]), "")).lower() == "right"
        elif is_right is None:
            is_right = True

        patch, centre, size = self._crop(img, np.asarray(box, np.float32), flip=not is_right)
        batch = {"img": patch.to(self.device),
                 "right": torch.tensor([1.0 if is_right else 0.0], device=self.device)}
        out = self.model(batch)

        joints = out["pred_keypoints_3d"][0].cpu().numpy()        # (21,3), wrist-relative
        verts = out["pred_vertices"][0].cpu().numpy()
        cam = out["pred_cam"][0].cpu().numpy()

        if not is_right:                      # mirror the right-hand prediction back to a left hand
            joints[:, 0] *= -1
            verts[:, 0] *= -1
            cam = cam.copy()
            cam[1] *= -1

        # weak-perspective crop camera -> full-image translation
        f = focal if focal is not None else self.cfg.EXTRA.FOCAL_LENGTH * max(img.shape[:2]) / 256.0
        s, tx, ty = float(cam[0]), float(cam[1]), float(cam[2])
        tz = 2.0 * f / (self.img_size * max(s, 1e-6))
        cx, cy = img.shape[1] / 2.0, img.shape[0] / 2.0
        transl = np.array([tx + 2.0 * (centre[0] - cx) / (s * self.img_size),
                           ty + 2.0 * (centre[1] - cy) / (s * self.img_size),
                           tz], np.float32) * (size / self.img_size) ** 0
        return dict(joints_rel=joints, joints=joints + transl, vertices=verts + transl,
                    mano_pose=out["pred_mano_params"]["hand_pose"][0].cpu().numpy(),
                    mano_betas=out["pred_mano_params"]["betas"][0].cpu().numpy(),
                    cam=cam, box=np.asarray(box), centre=centre, size=size, is_right=is_right)


if __name__ == "__main__":
    import glob
    m = WiLoRFull()
    for p in sorted(glob.glob("../data/ho3d/train/ABF12/rgb/*.jpg"))[:2]:
        img = cv2.imread(p)
        r = m(img)
        if r is None:
            print(p, "no detection"); continue
        j = r["joints_rel"]
        span = np.linalg.norm(j[12] - j[0]) * 100
        print(f"{Path(p).name}: joints {j.shape}, wrist->mid-tip {span:.1f} cm, "
              f"betas[0] {r['mano_betas'][0]:+.2f}")
