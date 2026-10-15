"""Crop / pad / colour-jitter helpers for PIL images (HR-only SISR pipeline)."""
from typing import Tuple

import numpy as np
import torch
from PIL import Image, ImageEnhance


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
