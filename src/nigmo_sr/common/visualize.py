"""Validation image dumps (LR-upscaled | SR | HR rows, LR-augmentation grids)."""
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def save_grid(t: torch.Tensor, path: str, nrow: int = 8):
    """Minimal replacement for torchvision.utils.save_image for NCHW or CHW tensors in [0,1]."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if t.dim() == 3:
        t = t.unsqueeze(0)
    t = t.detach().cpu().clamp(0, 1)
    n, c, h, w = t.shape
    nrow = max(1, int(nrow))
    nrow = min(nrow, n)  # avoid large empty black padding when n < nrow
    ncol = (n + nrow - 1) // nrow
    canvas = np.zeros((ncol * h, nrow * w, c), dtype=np.uint8)
    for idx in range(n):
        r = idx // nrow
        col = idx % nrow
        img = (t[idx].permute(1,2,0).numpy() * 255.0 + 0.5).astype(np.uint8)
        canvas[r*h:(r+1)*h, col*w:(col+1)*w, :] = img
    Image.fromarray(canvas, mode='RGB').save(path)


def save_lr_aug_batch(lr, out_dir, step, *, max_save=8, nrow=4, upscale_to=None):
    """Save a grid of LR (and optionally bicubic-upscaled LR) for degradation debugging."""
    os.makedirs(out_dir, exist_ok=True)
    B = min(lr.size(0), max_save)
    lr_small = lr[:B].detach().cpu().clamp(0, 1)
    save_grid(lr_small, os.path.join(out_dir, f"lr_step{step:06d}.png"), nrow=nrow)
    if upscale_to is not None:
        lr_up = F.interpolate(lr_small, size=upscale_to, mode="bicubic", align_corners=False)
        save_grid(lr_up, os.path.join(out_dir, f"lr_up_step{step:06d}.png"), nrow=nrow)


def save_triplets(lr, sr, hr, out_dir, step, scale, max_save=16):
    os.makedirs(out_dir, exist_ok=True)
    B = min(lr.size(0), max_save)
    for i in range(B):
        if scale == 1:
            lr_up = lr[i:i+1]
        else:
            lr_up = F.interpolate(lr[i:i+1], size=hr.shape[-2:], mode="bicubic", align_corners=False)
        row = torch.cat([lr_up, sr[i:i+1].clamp(0,1), hr[i:i+1]], dim=-1)
        save_grid(row, os.path.join(out_dir, f"step{step:06d}_idx{i}.png"))
