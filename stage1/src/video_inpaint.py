"""Video inpainting with E2FGVI, to erase the hand before drawing the robot gripper.

Our first attempt at the Phantom-style embodiment swap used `cv2.inpaint`, which fills a hole by
diffusing colour inward from its edge. That is designed for scratches, and on a whole arm it left
grey smears and ate part of the object. E2FGVI instead borrows pixels from neighbouring frames,
where the arm was somewhere else and the background was actually visible, so it reconstructs what
was really behind the hand rather than inventing a smooth guess. Phantom uses it for the same
reason.

Two compatibility notes. The released code imports `mmcv.runner`, removed in mmcv 2.x, only so
SPyNet can load optical-flow weights used in training; inference does not need them, so that
import is stubbed rather than pinning the ancient mmcv. The checkpoint is the HQ variant, which
accepts arbitrary resolutions instead of the fixed 432x240 of the base model.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import torch

E2FGVI_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "phantom-E2FGVI"
CKPT = E2FGVI_ROOT / "E2FGVI" / "release_model" / "E2FGVI-HQ-CVPR22.pth"


def _stub_mmcv() -> None:
    """Supply the only two mmcv symbols E2FGVI uses, so mmcv itself is not needed.

    The released code wants mmcv 1.x: `mmcv.runner` was deleted in 2.x, and mmcv-lite ships no
    compiled ops, so importing the real package fails either way. What is actually used is a
    Conv-Norm-Activation wrapper and a checkpoint loader. Reimplementing the wrapper with the
    same submodule name keeps the checkpoint's parameter keys valid, which is the only thing that
    has to match.
    """
    if "mmcv.ops" in sys.modules:
        return
    import torch.nn as nn

    class ConvModule(nn.Module):
        def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                     dilation=1, groups=1, bias="auto", norm_cfg=None, act_cfg=None, **kw):
            super().__init__()
            use_bias = (norm_cfg is None) if bias == "auto" else bias
            # attribute named `conv` so state-dict keys line up with the released weights
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding,
                                  dilation, groups, bias=use_bias)
            self.norm = None
            if norm_cfg is not None:
                self.norm = nn.BatchNorm2d(out_channels)
            self.activate = None
            if act_cfg is not None:
                kind = act_cfg.get("type", "ReLU")
                self.activate = {"ReLU": nn.ReLU(inplace=True),
                                 "LeakyReLU": nn.LeakyReLU(0.1, inplace=True)}.get(
                                     kind, nn.ReLU(inplace=True))

        def forward(self, x):
            x = self.conv(x)
            if self.norm is not None:
                x = self.norm(x)
            if self.activate is not None:
                x = self.activate(x)
            return x

    def load_checkpoint(model, filename, *a, **k):
        # SPyNet's pretrained flow weights are only needed for training losses.
        return model

    # Deformable convolution is the one piece that genuinely needs a kernel, and torchvision
    # ships the same operation. mmcv's modulated version is deform_conv2d with a mask, so this is
    # a true equivalent rather than an approximation, and it avoids compiling mmcv's extensions.
    from torchvision.ops import deform_conv2d

    class ModulatedDeformConv2d(nn.Module):
        def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                     dilation=1, groups=1, deform_groups=1, bias=True, **kw):
            super().__init__()
            self.in_channels, self.out_channels = in_channels, out_channels
            self.kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) \
                else tuple(kernel_size)
            self.stride = (stride, stride) if isinstance(stride, int) else tuple(stride)
            self.padding = (padding, padding) if isinstance(padding, int) else tuple(padding)
            self.dilation = (dilation, dilation) if isinstance(dilation, int) else tuple(dilation)
            self.groups, self.deform_groups = groups, deform_groups
            self.weight = nn.Parameter(torch.empty(
                out_channels, in_channels // groups, *self.kernel_size))
            self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
            nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

        def forward(self, x, offset, mask):
            return modulated_deform_conv2d(x, offset, mask, self.weight, self.bias,
                                           self.stride, self.padding, self.dilation,
                                           self.groups, self.deform_groups)

    def modulated_deform_conv2d(x, offset, mask, weight, bias=None, stride=1, padding=0,
                                dilation=1, groups=1, deform_groups=1):
        st = stride if isinstance(stride, tuple) else (stride, stride)
        pa = padding if isinstance(padding, tuple) else (padding, padding)
        di = dilation if isinstance(dilation, tuple) else (dilation, dilation)
        return deform_conv2d(x, offset, weight, bias=bias, stride=st, padding=pa,
                             dilation=di, mask=mask)

    base = types.ModuleType("mmcv")
    cnn = types.ModuleType("mmcv.cnn")
    runner = types.ModuleType("mmcv.runner")
    ops = types.ModuleType("mmcv.ops")
    def constant_init(module, val, bias=0):
        if hasattr(module, "weight") and module.weight is not None:
            nn.init.constant_(module.weight, val)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.constant_(module.bias, bias)

    cnn.ConvModule = ConvModule
    cnn.constant_init = constant_init
    runner.load_checkpoint = load_checkpoint
    ops.ModulatedDeformConv2d = ModulatedDeformConv2d
    ops.modulated_deform_conv2d = modulated_deform_conv2d
    base.cnn, base.runner, base.ops = cnn, runner, ops
    base.__path__ = []                       # make it look like a package for submodule imports
    sys.modules["mmcv"] = base
    sys.modules["mmcv.cnn"] = cnn
    sys.modules["mmcv.runner"] = runner
    sys.modules["mmcv.ops"] = ops


class VideoInpainter:
    def __init__(self, device: str | None = None, neighbor_stride: int = 5,
                 ref_stride: int = 10, num_ref: int = -1, max_batch: int = 10):
        if str(E2FGVI_ROOT) not in sys.path:
            sys.path.insert(0, str(E2FGVI_ROOT))
        _stub_mmcv()
        from E2FGVI.model.e2fgvi_hq import InpaintGenerator

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = InpaintGenerator()
        self.net.load_state_dict(torch.load(str(CKPT), map_location="cpu"))
        self.net.eval().to(self.device)
        self.neighbor_stride = neighbor_stride
        self.ref_stride = ref_stride
        self.num_ref = num_ref
        # the transformer attends across every frame handed to it at once, so a long clip is what
        # exhausts an 8 GB card rather than a large one
        self.max_batch = max_batch

    def _ref_index(self, f: int, length: int) -> list[int]:
        """Distant frames used as evidence for what the hole should contain."""
        if self.num_ref == -1:
            return [i for i in range(0, length, self.ref_stride)]
        idx, start = [], max(0, f - self.ref_stride * (self.num_ref // 2))
        end = min(length, f + self.ref_stride * (self.num_ref // 2))
        for i in range(start, end, self.ref_stride):
            if len(idx) < self.num_ref:
                idx.append(i)
        return idx

    @torch.no_grad()
    def __call__(self, frames: list[np.ndarray], masks: list[np.ndarray]) -> list[np.ndarray]:
        """frames: BGR uint8. masks: uint8, non-zero where pixels must be replaced."""
        assert len(frames) == len(masks) and frames, "need matching, non-empty sequences"
        import cv2
        h, w = frames[0].shape[:2]
        imgs = np.stack([f[:, :, ::-1] for f in frames]).astype(np.float32)
        msks = np.stack([(m > 0) for m in masks]).astype(np.float32)

        t_img = torch.from_numpy(imgs / 127.5 - 1.0).permute(0, 3, 1, 2)[None].to(self.device)
        t_msk = torch.from_numpy(msks)[None, :, None].to(self.device)
        masked = t_img * (1 - t_msk)

        # The focal transformer partitions each frame into windows, so the input must be a
        # multiple of 60 by 108, not merely of 8. The released code mirror-pads up to that size
        # and crops the prediction back, which keeps the border content plausible rather than
        # introducing a black edge the model would try to inpaint.
        MOD_H, MOD_W = 60, 108
        h_pad = (MOD_H - h % MOD_H) % MOD_H
        w_pad = (MOD_W - w % MOD_W) % MOD_W
        if h_pad:
            masked = torch.cat([masked, torch.flip(masked, [3])], 3)[:, :, :, :h + h_pad, :]
        if w_pad:
            masked = torch.cat([masked, torch.flip(masked, [4])], 4)[:, :, :, :, :w + w_pad]

        length = len(frames)
        comp = [None] * length
        for f in range(0, length, self.neighbor_stride):
            neighbours = list(range(max(0, f - self.neighbor_stride),
                                    min(length, f + self.neighbor_stride + 1)))
            sel = neighbours + self._ref_index(f, length)
            sel = sel[:self.max_batch]
            neighbours = [i for i in neighbours if i in sel]
            pred, _ = self.net(masked[:, sel], len(neighbours))
            pred = pred[:, :, :h, :w]                 # discard the mirror padding
            pred = (pred + 1) / 2
            for i, idx in enumerate(neighbours):
                p = pred[i].permute(1, 2, 0).cpu().numpy() * 255
                keep = imgs[idx] * (1 - msks[idx][..., None])
                out = keep + p * msks[idx][..., None]
                comp[idx] = out if comp[idx] is None else (comp[idx] * 0.5 + out * 0.5)

        return [np.clip(c, 0, 255).astype(np.uint8)[:, :, ::-1] for c in comp]


if __name__ == "__main__":
    import cv2
    inp = VideoInpainter()
    print("E2FGVI-HQ loaded")
    frames = [np.full((240, 320, 3), 120, np.uint8) for _ in range(8)]
    for i, f in enumerate(frames):
        cv2.circle(f, (60 + i * 20, 120), 25, (40, 200, 60), -1)
    masks = []
    for i in range(8):
        m = np.zeros((240, 320), np.uint8)
        cv2.circle(m, (60 + i * 20, 120), 30, 255, -1)
        masks.append(m)
    out = inp(frames, masks)
    print(f"inpainted {len(out)} frames, shape {out[0].shape}")
    resid = np.mean([np.abs(o.astype(int) - 120).mean() for o in out])
    print(f"mean deviation from the known background: {resid:.1f} "
          f"(low means the moving blob was removed cleanly)")
