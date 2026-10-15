"""PSNR / SSIM on [0,1] tensors (PSNR on BT.601 luma)."""
import torch
import torch.nn.functional as F

def to_y(img):  # simple luminance for PSNR/SSIM
    r, g, b = img[:,0:1], img[:,1:2], img[:,2:3]
    return 0.257*r + 0.504*g + 0.098*b + 16/255.0

def psnr(pred, target, eps=1e-10):
    # assume [0,1]
    y1 = to_y(pred).clamp(0,1)
    y2 = to_y(target).clamp(0,1)
    mse = F.mse_loss(y1, y2)
    return 10.0 * torch.log10(1.0 / (mse + eps))

# lightweight SSIM adapted for [0,1] tensors
def ssim(pred, target, window_size=11):
    C1, C2 = (0.01**2), (0.03**2)
    mu_x = F.avg_pool2d(pred, window_size, 1, window_size//2)
    mu_y = F.avg_pool2d(target, window_size, 1, window_size//2)
    sigma_x = F.avg_pool2d(pred*pred, window_size, 1, window_size//2) - mu_x*mu_x
    sigma_y = F.avg_pool2d(target*target, window_size, 1, window_size//2) - mu_y*mu_y
    sigma_xy = F.avg_pool2d(pred*target, window_size, 1, window_size//2) - mu_x*mu_y
    ssim_map = ((2*mu_x*mu_y + C1)*(2*sigma_xy + C2)) / ((mu_x**2 + mu_y**2 + C1)*(sigma_x + sigma_y + C2))
    # report on Y channel for convention
    return ssim_map.mean()
