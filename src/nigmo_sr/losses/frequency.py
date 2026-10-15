"""High-frequency losses.

* ``variant="spectrum"`` (SISR): compares rfft2 *magnitudes* above a radial
  cutoff (radius normalized to [0, 1]).
* ``variant="highpass"`` (VSR): masks the full fft2, transforms back, and
  compares the high-passed images in the spatial domain.
"""
import torch
import torch.nn as nn


class FrequencyLoss(nn.Module):
    def __init__(self, cutoff: float = 0.25, mode="l1", variant="spectrum"):
        super().__init__()
        assert mode in {"l1", "l2"}
        assert variant in {"spectrum", "highpass"}
        if variant == "spectrum":
            assert 0.0 < cutoff < 1.0
        self.cutoff = cutoff
        self.mode = mode
        self.variant = variant

    def _spectrum(self, pred, target):
        # rfft2 over last two dims; compare magnitude
        P = torch.fft.rfft2(pred, norm="ortho")
        T = torch.fft.rfft2(target, norm="ortho")
        magP, magT = P.abs(), T.abs()

        # build radial high-pass mask
        B, C, H, W_r = magP.shape
        H_full = pred.shape[-2]
        W_full = pred.shape[-1]
        yy = torch.linspace(-1, 1, steps=H_full, device=pred.device).unsqueeze(1).expand(H_full, W_full)
        xx = torch.linspace(-1, 1, steps=W_full, device=pred.device).unsqueeze(0).expand(H_full, W_full)
        rr = torch.sqrt(xx * xx + yy * yy)  # 0 (center) to ~sqrt(2)
        rr = rr / rr.max()                  # normalize to [0,1]
        hp = (rr >= self.cutoff).float()    # HxW
        # rfft width is W_full//2+1
        hp_r = hp[:, :W_r][None, None, :, :]
        if self.mode == "l1":
            return (hp_r * (magP - magT).abs()).mean()
        diff = hp_r * (magP - magT)
        return (diff * diff).mean()

    def _highpass(self, pred, target):
        B, C, H, W = pred.shape
        fx = torch.fft.fft2(pred, norm="ortho")
        fy = torch.fft.fft2(target, norm="ortho")
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=pred.device),
                                torch.linspace(-1, 1, W, device=pred.device), indexing="ij")
        rr = torch.sqrt(xx ** 2 + yy ** 2)
        mask = (rr >= self.cutoff).float().view(1, 1, H, W)
        hp = torch.fft.ifft2(fx * mask, norm="ortho").real
        ht = torch.fft.ifft2(fy * mask, norm="ortho").real
        return (hp - ht).abs().mean() if self.mode == "l1" else (hp - ht).pow(2).mean()

    def forward(self, pred, target):
        if self.variant == "highpass":
            return self._highpass(pred, target)
        return self._spectrum(pred, target)
