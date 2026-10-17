"""HaMeR as a drop-in alternative to WiLoR, behind the same interface.

Both models do the same thing: a ViT regresses MANO parameters from a cropped hand, and 3D
joints follow from the hand model. HaMeR is the older of the two and trains on ten datasets
where WiLoR trains on fourteen, with HaMeR's list a strict subset, so a fair benchmark for one is
fair for both. We have WiLoR measured at 6.6 mm Procrustes-aligned on HO-Cap and nothing measured
for HaMeR, which is the gap this closes.

HaMeR ships no hand detector; its demo finds hands by running ViTDet for people and ViTPose for
body keypoints, then cropping around the wrists. That is a heavy stack to install for a box we
already have, so this wrapper takes the box from WiLoR's detector instead. The comparison stays
fair because both models then see the same crop.

Left hands are mirrored in and out, exactly as for WiLoR: the network models a right hand only,
and skipping that step silently returns a plausible right hand for left-hand input.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HAMER_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "hamer"


def _stub_renderers() -> None:
    """The repo imports pyrender at module load for visualisation we never call."""
    import types

    class _Any:
        def __init__(self, *a, **k):
            pass

        def __call__(self, *a, **k):
            return self

    for name in ("pyrender", "trimesh"):
        if name in sys.modules:
            continue
        mod = types.ModuleType(name)
        mod.__file__ = f"<stub {name}>"
        mod.__getattr__ = lambda attr: (_Any if not attr.startswith("__")
                                        else (_ for _ in ()).throw(AttributeError(attr)))
        sys.modules[name] = mod


class HaMeRFull:
    def __init__(self, device: str | None = None, rescale_factor: float = 2.0):
        if str(HAMER_ROOT) not in sys.path:
            sys.path.insert(0, str(HAMER_ROOT))
        _stub_renderers()
        from hamer.configs import get_config
        from hamer.models import HAMER

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_dir = HAMER_ROOT / "_DATA" / "hamer_ckpts"
        cfg = get_config(str(ckpt_dir / "model_config.yaml"), update_cachedir=True)
        cfg.defrost()
        # point MANO at the copy we obtained by registering, inside the layout HaMeR expects
        cfg.MANO.DATA_DIR = str(HAMER_ROOT / "_DATA" / "data") + "/"
        cfg.MANO.MODEL_PATH = str(HAMER_ROOT / "_DATA" / "data" / "mano")
        cfg.MANO.MEAN_PARAMS = str(HAMER_ROOT / "_DATA" / "data" / "mano_mean_params.npz")
        # smplx reads .npz natively; the released .pkl needs chumpy, which no longer builds
        cfg.MANO.EXT = "npz"
        if "PRETRAINED_WEIGHTS" in cfg.MODEL.BACKBONE:
            cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS")
        cfg.freeze()

        self.model = HAMER.load_from_checkpoint(
            str(ckpt_dir / "checkpoints" / "hamer.ckpt"), strict=False, cfg=cfg)
        self.model.eval().to(self.device)
        self.cfg = cfg
        self.img_size = cfg.MODEL.IMAGE_SIZE
        self.mean = 255.0 * np.array(cfg.MODEL.IMAGE_MEAN)
        self.std = 255.0 * np.array(cfg.MODEL.IMAGE_STD)
        self.rescale_factor = rescale_factor

    def _crop(self, img: np.ndarray, box: np.ndarray, flip: bool):
        centre = (box[2:4] + box[0:2]) / 2.0
        size = float(np.max(box[2:4] - box[0:2]) * self.rescale_factor)
        half = size / 2.0
        M = np.array([[self.img_size / size, 0, -(centre[0] - half) * self.img_size / size],
                      [0, self.img_size / size, -(centre[1] - half) * self.img_size / size]],
                     np.float32)
        patch = cv2.warpAffine(img, M, (self.img_size, self.img_size), flags=cv2.INTER_LINEAR)
        if flip:
            patch = patch[:, ::-1]
        rgb = ((patch[:, :, ::-1].astype(np.float32) - self.mean) / self.std).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))[None], centre, size

    @torch.no_grad()
    def __call__(self, img: np.ndarray, box: np.ndarray, is_right: bool = True) -> dict | None:
        patch, centre, size = self._crop(img, np.asarray(box, np.float32), flip=not is_right)
        batch = {"img": patch.to(self.device),
                 "right": torch.tensor([1.0 if is_right else 0.0], device=self.device)}
        out = self.model(batch)

        joints = out["pred_keypoints_3d"][0].cpu().numpy()
        verts = out["pred_vertices"][0].cpu().numpy()
        if not is_right:
            joints = joints.copy()
            verts = verts.copy()
            joints[:, 0] *= -1
            verts[:, 0] *= -1
        return dict(joints_rel=joints, vertices=verts,
                    cam=out["pred_cam"][0].cpu().numpy(),
                    box=np.asarray(box), centre=centre, size=size, is_right=is_right)


if __name__ == "__main__":
    import hand_backends as hb
    from multiview import ROOT

    seq, cam = "20231025_170231", "105322251564"
    det = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer="right")
    m = HaMeRFull()
    for p in sorted((ROOT / "subject_1" / seq / cam).glob("color_*.jpg"))[:2]:
        img = cv2.imread(str(p))
        hf = det(img)
        if not hf.ok:
            print(p.name, "no detection")
            continue
        lo, hi = hf.uv.min(0), hf.uv.max(0)
        r = m(img, np.concatenate([lo, hi]), is_right=True)
        j = r["joints_rel"]
        print(f"{p.name}: joints {j.shape}, wrist->mid-tip "
              f"{np.linalg.norm(j[12] - j[0]) * 100:.1f} cm")
