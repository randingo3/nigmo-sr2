
"""
sisr_random_degrade.py

Adapter around the standalone random_degrade.py pipeline for use as *LR-only*
augmentation in SISR training.

Design goals:
- no disk IO, no logging
- keep the original pipeline structure:
    pre-ops  -> downscale to target LR size -> post-ops
- optional deterministic seeding per-sample (useful for validation reproducibility)

This module intentionally depends on random_degrade.py (your standalone script),
but only uses its in-memory degradation function.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Optional, Tuple, Union

import numpy as np
from PIL import Image

# Import the in-memory pipeline (already preserves pre-ops -> resize -> post-ops)
from .random_degrade_wpresets import degrade_for_sisr  # type: ignore

import random as _py_random


@contextmanager
def _seed_context(seed: Optional[int]):
    """
    Temporarily seed Python's random and NumPy's RNG, restoring their states after.
    This makes degradation deterministic *without* permanently affecting global RNG.
    """
    if seed is None:
        yield
        return

    py_state = _py_random.getstate()
    np_state = np.random.get_state()

    # Keep NumPy seed within uint32 range
    np_seed = int(seed) % (2**32 - 1)
    _py_random.seed(int(seed))
    np.random.seed(np_seed)
    try:
        yield
    finally:
        _py_random.setstate(py_state)
        np.random.set_state(np_state)


def degrade_from_hr(
    hr_img: Union[Image.Image, np.ndarray],
    out_size: Tuple[int, int],
    *,
    seed: Optional[int] = None,
) -> Image.Image:
    """
    Generate a degraded LR image from an HR image using the pipeline in random_degrade.py.

    Args:
        hr_img: PIL.Image (RGB preferred) or HxWxC uint8 NumPy array.
        out_size: (lr_w, lr_h)
        seed: optional seed for deterministic degradation (good for validation)

    Returns:
        PIL.Image RGB of size out_size.
    """
    if isinstance(hr_img, np.ndarray):
        if hr_img.dtype != np.uint8:
            hr_img = np.clip(hr_img, 0, 255).astype(np.uint8)
        hr_img = Image.fromarray(hr_img, mode="RGB")
    else:
        hr_img = hr_img.convert("RGB")

    with _seed_context(seed):
        lr = degrade_for_sisr(hr_img, out_size)

    # Ensure expected mode/size
    lr = lr.convert("RGB")
    if lr.size != (int(out_size[0]), int(out_size[1])):
        lr = lr.resize((int(out_size[0]), int(out_size[1])), Image.LANCZOS)
    return lr
