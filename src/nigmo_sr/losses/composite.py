"""Weighted reconstruction loss used by every SISR/VSR trainer.

``variant`` picks the SISR or VSR flavour of the gradient, frequency and
perceptual terms (see their modules). The VGG network is only built when
``l_perc > 0``.
"""
import torch.nn as nn

from .frequency import FrequencyLoss
from .gradient import GradientLoss
from .perceptual import PerceptualLoss
from .pixel import PixelLoss

_VARIANTS = {
    "sisr": dict(gradient="xy", frequency="spectrum", perceptual="sisr", cutoff=0.25),
    "vsr": dict(gradient="magnitude", frequency="highpass", perceptual="vsr", cutoff=0.20),
}


class CompositeLoss(nn.Module):
    """
    Weighted sum of chosen terms. Example:
      loss = CompositeLoss(l_pix=1.0, l_grad=0.1, l_freq=0.05, l_perc=0.0, variant="sisr")
    """

    def __init__(self, l_pix=1.0, l_grad=0.0, l_freq=0.0, l_perc=0.0, pixel_mode="l1",
                 freq_cutoff=None, variant="sisr", perceptual_pretrained=True, perceptual_variant=None):
        super().__init__()
        cfg = _VARIANTS[variant]
        self.variant = variant
        self.l_pix = l_pix
        self.l_grad = l_grad
        self.l_freq = l_freq
        self.l_perc = l_perc
        self.pix = PixelLoss(pixel_mode)
        self.grad = GradientLoss("l1", variant=cfg["gradient"])
        cutoff = cfg["cutoff"] if freq_cutoff is None else freq_cutoff
        self.freq = FrequencyLoss(cutoff, "l1", variant=cfg["frequency"])
        perc_var = perceptual_variant if perceptual_variant is not None else cfg["perceptual"]
        self.perc = PerceptualLoss(perc_var, pretrained=perceptual_pretrained) if l_perc > 0 else None

    def forward(self, pred, target):
        loss = 0.0
        if self.l_pix > 0: loss = loss + self.l_pix * self.pix(pred, target)
        if self.l_grad > 0: loss = loss + self.l_grad * self.grad(pred, target)
        if self.l_freq > 0: loss = loss + self.l_freq * self.freq(pred, target)
        if self.l_perc > 0: loss = loss + self.l_perc * self.perc(pred, target)
        return loss
