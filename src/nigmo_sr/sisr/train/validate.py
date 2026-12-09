import torch

from ...common.visualize import save_triplets
from ...metrics import psnr, ssim


def validate(model, val_loader, device, *, save_dir=None, step=None, scale=2, max_save=16, lpips_metric=None):
    """Mean PSNR/SSIM (and LPIPS) over ``val_loader``; saves triplets up to ``max_save``."""
    was_training = model.training
    model.eval()
    p_list, s_list, l_list = [], [], []
    vis_lr, vis_sr, vis_hr = [], [], []
    vis_n = 0
    with torch.no_grad():
        for lr, hr in val_loader:
            lr, hr = lr.to(device), hr.to(device)
            sr = model(lr).clamp(0, 1)
            p_list.append(psnr(sr, hr).item())
            s_list.append(ssim(sr, hr).item())
            if lpips_metric is not None:
                l_list += lpips_metric(sr, hr).tolist()
            if (save_dir is not None) and (step is not None) and vis_n < max_save:
                take = min(lr.size(0), max_save - vis_n)
                vis_lr.append(lr[:take].detach().cpu())
                vis_sr.append(sr[:take].detach().cpu())
                vis_hr.append(hr[:take].detach().cpu())
                vis_n += take
    if vis_lr:
        save_triplets(torch.cat(vis_lr, dim=0), torch.cat(vis_sr, dim=0), torch.cat(vis_hr, dim=0),
                      save_dir, step, scale, max_save)
    model.train(was_training)
    psnr_avg = sum(p_list) / len(p_list)
    ssim_avg = sum(s_list) / len(s_list)
    lpips_avg = (sum(l_list) / len(l_list)) if l_list else None
    return psnr_avg, ssim_avg, lpips_avg


def format_val(tag, step, v_psnr, v_ssim, v_lpips=None):
    msg = f"[{tag}] step {step} | PSNR {v_psnr:.2f} dB | SSIM {v_ssim:.4f}"
    if v_lpips is not None:
        msg += f" | LPIPS {v_lpips:.4f}"
    return msg
