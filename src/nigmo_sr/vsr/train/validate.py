"""Sequence validation for both VSR trainers."""
from __future__ import annotations

import os
from typing import Tuple

import torch
import torch.nn.functional as F
import torchvision.utils as vutils

from ...metrics import psnr, ssim


# ---------------------------------------------------------------- window models (VSRNet / PropVSR)

def _center_crop_seq(lr_seq, hr_seq, hr_crop, scale):
    """
    lr_seq, hr_seq: lists of tensors [B,3,H,W]
    hr_crop: size on HR. lr_crop derived = hr_crop//scale
    Returns cropped copies (no grads).
    """
    if hr_crop <= 0:
        return lr_seq, hr_seq
    lr_crop = max(1, hr_crop // scale)

    B, C, Hlr, Wlr = lr_seq[0].shape
    Hhr, Whr = hr_seq[0].shape[-2:]

    # clamp to valid multiples
    lr_crop = min(lr_crop, Hlr, Wlr)
    hr_crop = min(hr_crop, Hhr, Whr)
    # re-sync multiple
    hr_crop = (lr_crop * scale)

    y0_lr = max(0, (Hlr - lr_crop)//2)
    x0_lr = max(0, (Wlr - lr_crop)//2)
    y0_hr = y0_lr * scale
    x0_hr = x0_lr * scale

    lr_seq_c = [x[..., y0_lr:y0_lr+lr_crop, x0_lr:x0_lr+lr_crop].contiguous() for x in lr_seq]
    hr_seq_c = [x[..., y0_hr:y0_hr+hr_crop, x0_hr:x0_hr+hr_crop].contiguous() for x in hr_seq]
    return lr_seq_c, hr_seq_c


def _save_triplets_seq(lr_seq, sr_seq, hr_seq, out_dir, seq_name, step, scale, max_save=300):
    """
    lr_seq, sr_seq, hr_seq: lists of tensors [B,3,H,W] for each frame in a sequence (same B)
    Save up to max_save frames for the first batch only.
    """
    os.makedirs(out_dir, exist_ok=True)
    B = lr_seq[0].size(0)
    save_b = min(B, 1)  # save only the first item in the batch to keep grids compact
    T = len(lr_seq)
    idxs = list(range(min(T, max_save)))
    for t in idxs:
        lr_t = lr_seq[t][:save_b]
        sr_t = sr_seq[t][:save_b].clamp(0,1)
        hr_t = hr_seq[t][:save_b]
        if scale == 1:
            lr_up = lr_t
        else:
            lr_up = F.interpolate(lr_t, size=hr_t.shape[-2:], mode='bicubic', align_corners=False)
        row = torch.cat([lr_up, sr_t, hr_t], dim=-1)
        vutils.save_image(row, os.path.join(out_dir, f"{seq_name}_step{step:06d}_t{t:04d}.png"))


@torch.no_grad()
def validate(model, val_loader, device, *, save_root=None, step=None, scale=2, lpips_metric=None, T=5, val_crop=0, val_max_save=24):
    was_training = model.training
    model.eval()
    p_list, s_list, l_list = [], [], []
    for batch in val_loader:
        lr_seq, hr_seq, seq_name, frame_idxs = batch
        lr_seq = [x.to(device) for x in lr_seq]
        hr_seq = [x.to(device) for x in hr_seq]
        if val_crop and val_crop > 0:
            lr_seq, hr_seq = _center_crop_seq(lr_seq, hr_seq, val_crop, scale)
        sr_seq = model.infer_sequence(lr_seq, T=T)
        seq_psnr = [psnr(sr_seq[i], hr_seq[i]).item() for i in range(len(sr_seq))]
        seq_ssim = [ssim(sr_seq[i], hr_seq[i]).item() for i in range(len(sr_seq))]
        p_list.append(sum(seq_psnr)/len(seq_psnr))
        s_list.append(sum(seq_ssim)/len(seq_ssim))
        if lpips_metric is not None:
            lp = torch.stack([lpips_metric(sr_seq[i].clamp(0,1), hr_seq[i]).mean()
                              for i in range(len(sr_seq))]).mean().item()
            l_list.append(lp)
        if (save_root is not None) and (step is not None):
            out_dir = os.path.join(save_root, seq_name[0])
            _save_triplets_seq(
                lr_seq,
                sr_seq,
                hr_seq,
                out_dir,
                seq_name[0],
                step,
                scale,
                max_save=val_max_save
            )
    model.train(was_training)
    psnr_avg = sum(p_list)/len(p_list) if p_list else 0.0
    ssim_avg = sum(s_list)/len(s_list) if s_list else 0.0
    lpips_avg = (sum(l_list)/len(l_list)) if l_list else None
    return psnr_avg, ssim_avg, lpips_avg


# ---------------------------------------------------------------- whole-clip models (BasicVSR++)

def center_crop_pair(lr: torch.Tensor, hr: torch.Tensor, hr_crop: int, scale: int):
    if not hr_crop or hr_crop <= 0:
        return lr, hr
    lr_crop = hr_crop // scale
    h, w = lr.shape[-2:]
    lr_crop = min(lr_crop, h, w)
    y = max(0, (h - lr_crop) // 2)
    x = max(0, (w - lr_crop) // 2)
    lr = lr[..., y:y + lr_crop, x:x + lr_crop]
    hr = hr[..., y * scale:(y + lr_crop) * scale, x * scale:(x + lr_crop) * scale]
    return lr.contiguous(), hr.contiguous()


@torch.no_grad()
def validate_clips(
    model,
    loader,
    device,
    *,
    amp: bool,
    scale: int,
    val_crop: int,
    save_dir: str | None,
    step: int,
    max_save: int,
) -> Tuple[float, float]:
    was_training = model.training
    model.eval()
    p_vals, s_vals = [], []
    for lr, hr, names in loader:
        # DataLoader adds B=1: [1,T,3,H,W]
        lr = lr.to(device, non_blocking=True)
        hr = hr.to(device, non_blocking=True)
        lr, hr = center_crop_pair(lr, hr, val_crop, scale)

        if device.type == "cuda":
            with torch.amp.autocast("cuda", enabled=amp):
                sr = model(lr)
        else:
            sr = model(lr)
        sr = sr.clamp(0, 1)

        for i in range(sr.size(1)):
            p_vals.append(psnr(sr[:, i], hr[:, i]).item())
            s_vals.append(ssim(sr[:, i], hr[:, i]).item())

        if save_dir:
            name = names[0] if isinstance(names, (list, tuple)) else str(names)
            out_dir = os.path.join(save_dir, name)
            os.makedirs(out_dir, exist_ok=True)
            count = min(sr.size(1), max_save)
            for i in range(count):
                base = F.interpolate(lr[:, i], scale_factor=scale, mode="bilinear", align_corners=False) if scale != 1 else lr[:, i]
                row = torch.cat([base.clamp(0, 1), sr[:, i], hr[:, i]], dim=-1)
                vutils.save_image(row, os.path.join(out_dir, f"step{step:07d}_t{i:03d}.png"))

    model.train(was_training)
    return (
        sum(p_vals) / max(1, len(p_vals)),
        sum(s_vals) / max(1, len(s_vals)),
    )
