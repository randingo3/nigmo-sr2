"""
HR-only dataset for SISR training: LR is synthesized on the fly.

HR pipeline:
- load HR
- crop (random or center) to hr_crop_size
- optional shared geometric aug (flip/rot)
- synthesize LR from HR:
    - degraded LR (LR-only) with probability lr_degrade_prob
      (random preset from nigmo_sr.sisr.degradation)
    - else clean bicubic downsample
- optional shared color jitter (identical params) applied to BOTH HR and LR

Outputs:
    lr_tensor, hr_tensor as torch.float32 in [0,1], shape (3,H,W)
"""
from __future__ import annotations

from typing import Optional

import torch
from PIL import Image
from torch.utils.data import Dataset

from ...common.image_io import list_images
from ..degradation import degrade_from_hr
from .transforms import _apply_shared_color_jitter, _center_crop, _random_crop, _reflect_pad, _to_tensor


class HROnlySISRDataset(Dataset):
    def __init__(
        self,
        hr_dir: str,
        *,
        hr_crop_size: int,
        scale: int,
        crop_mode: str = "random",  # random | center
        hflip_prob: float = 0.5,
        vflip_prob: float = 0.0,
        rot90_prob: float = 0.0,
        # shared color aug params (apply to BOTH HR and LR)
        color_jitter_prob: float = 0.3,
        cj_brightness: float = 0.1,
        cj_contrast: float = 0.1,
        cj_saturation: float = 0.1,
        cj_hue: float = 0.02,
        # LR-only degrade
        lr_degrade_prob: float = 1.0,
        # deterministic degradation in validation: seed + idx
        deterministic_degrade_seed: Optional[int] = None,
        degrade_pad_hr: int = 0,
    ):
        super().__init__()
        self.paths = list_images(hr_dir, recursive=True)
        if not self.paths:
            raise FileNotFoundError(f"No images found in: {hr_dir}")

        self.hr_crop = int(hr_crop_size)
        self.scale = int(scale)
        self.crop_mode = crop_mode
        self.hflip_prob = float(hflip_prob)
        self.vflip_prob = float(vflip_prob)
        self.rot90_prob = float(rot90_prob)

        self.color_jitter_prob = float(color_jitter_prob)
        self.cj_brightness = float(cj_brightness)
        self.cj_contrast = float(cj_contrast)
        self.cj_saturation = float(cj_saturation)
        self.cj_hue = float(cj_hue)

        self.lr_degrade_prob = float(lr_degrade_prob)
        self.det_seed = deterministic_degrade_seed
        self.degrade_pad_hr = int(degrade_pad_hr)

        assert self.hr_crop % self.scale == 0, "hr_crop_size must be divisible by scale"
        self.lr_size = (self.hr_crop // self.scale, self.hr_crop // self.scale)  # (w,h)

    def __len__(self):
        return len(self.paths)

    def _per_sample_rng(self, idx: int) -> Optional[torch.Generator]:
        if self.det_seed is None:
            return None
        g = torch.Generator()
        g.manual_seed(int(self.det_seed + idx * 10007))
        return g

    def __getitem__(self, idx: int):
        hr = Image.open(self.paths[idx]).convert("RGB")
        rng = self._per_sample_rng(idx)

        # crop
        if self.crop_mode == "center":
            hr = _center_crop(hr, self.hr_crop)
        else:
            hr = _random_crop(hr, self.hr_crop, rng=rng)

        # shared geometric aug
        if torch.rand((), generator=rng).item() < self.hflip_prob:
            hr = hr.transpose(Image.FLIP_LEFT_RIGHT)
        if torch.rand((), generator=rng).item() < self.vflip_prob:
            hr = hr.transpose(Image.FLIP_TOP_BOTTOM)
        if torch.rand((), generator=rng).item() < self.rot90_prob:
            hr = hr.transpose(Image.ROTATE_90)

        # LR synthesis
        use_degrade = (torch.rand((), generator=rng).item() < self.lr_degrade_prob)
        if use_degrade:
            seed = (self.det_seed + idx) if (self.det_seed is not None) else None

            # Optional reflect padding to suppress dark/bright edge artifacts from kernels (echo/emboss/blur/etc).
            # We pad in HR space, generate a *padded* LR, then center-crop back to the desired LR size.
            pad_hr = max(0, int(self.degrade_pad_hr))
            if pad_hr > 0:
                # Align padding to scale so cropping lands exactly on LR pixels.
                pad_hr_eff = (pad_hr // self.scale) * self.scale
                pad_lr = pad_hr_eff // self.scale
                if pad_lr > 0:
                    hr_pad = _reflect_pad(hr, pad_hr_eff)
                    lr_pad_size = (self.lr_size[0] + 2 * pad_lr, self.lr_size[1] + 2 * pad_lr)
                    lr_pad = degrade_from_hr(hr_pad, lr_pad_size, seed=seed)
                    lr = lr_pad.crop((pad_lr, pad_lr, pad_lr + self.lr_size[0], pad_lr + self.lr_size[1]))
                else:
                    lr = degrade_from_hr(hr, self.lr_size, seed=seed)
            else:
                lr = degrade_from_hr(hr, self.lr_size, seed=seed)
        else:
            lr = hr.resize(self.lr_size, Image.BICUBIC)

        # shared color jitter
        if self.color_jitter_prob > 0 and (torch.rand((), generator=rng).item() < self.color_jitter_prob):
            hr, lr = _apply_shared_color_jitter(
                hr, lr,
                brightness=self.cj_brightness,
                contrast=self.cj_contrast,
                saturation=self.cj_saturation,
                hue=self.cj_hue,
                rng=rng,
            )

        return _to_tensor(lr), _to_tensor(hr)


# Original name (it was never really "unpaired": HR only, LR synthesized).
UnpairedSISRDataset = HROnlySISRDataset
