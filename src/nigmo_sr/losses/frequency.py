"""High-frequency losses.

* ``variant="spectrum"`` (SISR): compares rfft2 *magnitudes* above a radial
  cutoff (radius normalized to [0, 1]).
* ``variant="highpass"`` (VSR): masks the full fft2, transforms back, and
  compares the high-passed images in the spatial domain.
"""
import math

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
        # Compute FFT in float32 (cuFFT fp16 rejects non-power-of-two sizes).
        pred_f, target_f = pred.float(), target.float()
        P = torch.fft.rfft2(pred_f, norm="ortho")
        T = torch.fft.rfft2(target_f, norm="ortho")
        magP, magT = P.abs(), T.abs()

        # Radial frequency in [0, 1] matching unshifted rfft2 layout (DC at (0, 0),
        # Nyquist at (H//2, W//2)).
        H_full, W_full = pred_f.shape[-2], pred_f.shape[-1]
        fy = torch.fft.fftfreq(H_full, device=pred.device, dtype=torch.float32) * 2.0
        fx = torch.fft.rfftfreq(W_full, device=pred.device, dtype=torch.float32) * 2.0
        yy, xx = torch.meshgrid(fy, fx, indexing="ij")
        rr = torch.sqrt(xx * xx + yy * yy) / math.sqrt(2.0)  # 0 (DC) to 1 (diagonal Nyquist)
        hp_r = (rr >= self.cutoff).float()[None, None, :, :]
        if self.mode == "l1":
            return (hp_r * (magP - magT).abs()).mean()
        diff = hp_r * (magP - magT)
        return (diff * diff).mean()

    def _highpass(self, pred, target):
        pred_f, target_f = pred.float(), target.float()
        _, _, H, W = pred_f.shape
        fx = torch.fft.fft2(pred_f, norm="ortho")
        fy = torch.fft.fft2(target_f, norm="ortho")
        freq_y = torch.fft.fftfreq(H, device=pred.device, dtype=torch.float32) * 2.0
        freq_x = torch.fft.fftfreq(W, device=pred.device, dtype=torch.float32) * 2.0
        yy, xx = torch.meshgrid(freq_y, freq_x, indexing="ij")
        rr = torch.sqrt(xx * xx + yy * yy)  # 0 (DC) to sqrt(2) (diagonal Nyquist)
        mask = (rr >= self.cutoff).float().view(1, 1, H, W)
        hp = torch.fft.ifft2(fx * mask, norm="ortho").real
        ht = torch.fft.ifft2(fy * mask, norm="ortho").real
        return (hp - ht).abs().mean() if self.mode == "l1" else (hp - ht).pow(2).mean()

    def forward(self, pred, target):
        if self.variant == "highpass":
            return self._highpass(pred, target)
        return self._spectrum(pred, target)
