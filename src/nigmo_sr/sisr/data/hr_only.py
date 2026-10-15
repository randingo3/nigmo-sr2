
"""
sisr_data_unpaired.py

HR-only dataset for SISR training without requiring torchvision (some environments
lack compiled torchvision ops).

HR pipeline:
- load HR
- crop (random or center) to hr_crop_size
- optional shared geometric aug (flip/rot)
- synthesize LR from HR:
    - degraded LR (LR-only) with probability lr_degrade_prob
    - else clean bicubic downsample
- optional shared color jitter (identical params) applied to BOTH HR and LR

Outputs:
    lr_tensor, hr_tensor as torch.float32 in [0,1], shape (3,H,W)
"""
from __future__ import annotations

import os
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance

import torch
from torch.utils.data import Dataset

from degradation_modules.sisr_random_degrade import degrade_from_hr

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _list_images(folder: str) -> List[str]:
    paths: List[str] = []
    for root, _, files in os.walk(folder):
        for fn in files:
            if os.path.splitext(fn)[1].lower() in IMG_EXTS:
                paths.append(os.path.join(root, fn))
    paths.sort()
    return paths


def _to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.float32) / 255.0  # HWC
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    arr = arr.transpose(2, 0, 1)  # CHW
    return torch.from_numpy(arr)


def _reflect_pad(img: Image.Image, pad: int) -> Image.Image:
    """Reflect-pad an RGB image by `pad` pixels on each side."""
    if pad <= 0:
        return img
    arr = np.asarray(img, dtype=np.uint8)
    arr = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    return Image.fromarray(arr, mode="RGB")



def _random_crop(img: Image.Image, size: int, *, rng: torch.Generator) -> Image.Image:
    w, h = img.size
    if w < size or h < size:
        scale = max(size / w, size / h)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        img = img.resize((new_w, new_h), Image.BICUBIC)
        w, h = img.size

    x = int(torch.randint(0, w - size + 1, (1,), generator=rng).item())
    y = int(torch.randint(0, h - size + 1, (1,), generator=rng).item())
    return img.crop((x, y, x + size, y + size))


def _center_crop(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    if w < size or h < size:
        scale = max(size / w, size / h)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        img = img.resize((new_w, new_h), Image.BICUBIC)
        w, h = img.size
    x = (w - size) // 2
    y = (h - size) // 2
    return img.crop((x, y, x + size, y + size))


def _hue_shift(img: Image.Image, hue_delta: float) -> Image.Image:
    """
    hue_delta: float in [-0.5, 0.5] where 1.0 == full rotation.
    Implemented by shifting the H channel in HSV space.
    """
    if abs(hue_delta) < 1e-8:
        return img
    hsv = img.convert("HSV")
    h, s, v = hsv.split()
    h_arr = np.asarray(h, dtype=np.uint8).astype(np.int16)
    shift = int(round(hue_delta * 255.0))
    h_arr = (h_arr + shift) % 256
    h2 = Image.fromarray(h_arr.astype(np.uint8), mode="L")
    out = Image.merge("HSV", (h2, s, v)).convert("RGB")
    return out


def _apply_shared_color_jitter(
    hr: Image.Image,
    lr: Image.Image,
    *,
    brightness: float,
    contrast: float,
    saturation: float,
    hue: float,
    rng: torch.Generator,
) -> Tuple[Image.Image, Image.Image]:
    # Sample identical factors for both images
    b = float(torch.empty(1).uniform_(max(0.0, 1.0 - brightness), 1.0 + brightness, generator=rng).item()) if brightness > 0 else 1.0
    c = float(torch.empty(1).uniform_(max(0.0, 1.0 - contrast), 1.0 + contrast, generator=rng).item()) if contrast > 0 else 1.0
    s = float(torch.empty(1).uniform_(max(0.0, 1.0 - saturation), 1.0 + saturation, generator=rng).item()) if saturation > 0 else 1.0
    h = float(torch.empty(1).uniform_(-hue, hue, generator=rng).item()) if hue > 0 else 0.0

    def apply(img: Image.Image) -> Image.Image:
        out = img
        if brightness > 0:
            out = ImageEnhance.Brightness(out).enhance(b)
        if contrast > 0:
            out = ImageEnhance.Contrast(out).enhance(c)
        if saturation > 0:
            out = ImageEnhance.Color(out).enhance(s)
        if hue > 0:
            out = _hue_shift(out, h)
        return out

    return apply(hr), apply(lr)


class UnpairedSISRDataset(Dataset):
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
        self.paths = _list_images(hr_dir)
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

    def _per_sample_rng(self, idx: int) -> torch.Generator:
        g = torch.Generator()
        g.manual_seed(int(12345 + idx * 10007))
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
