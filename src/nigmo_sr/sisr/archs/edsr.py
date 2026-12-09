"""EDSR-Lite: the original SISR baseline (with optional global residual & upsampler activation)."""
import torch.nn as nn
import torch.nn.functional as F

from ...common.blocks import ResBlock, Upsampler, default_conv


class EDSRLite(nn.Module):
    """
    Original baseline kept for compatibility.

    Opt-in improvements for new runs (both default False to preserve legacy checkpoints):
      * ``global_residual``: predict a residual over a bicubic upsample of the LR input.
      * ``upsample_act``: insert ReLU after each PixelShuffle stage (gives x4 a nonlinearity).
    """
    def __init__(
        self,
        scale=2,
        n_feats=64,
        n_resblocks=8,
        in_ch=3,
        out_ch=3,
        k=3,
        global_residual=False,
        upsample_act=False,
    ):
        super().__init__()
        self.scale = scale
        self.global_residual = bool(global_residual)
        self.upsample_act = bool(upsample_act)
        self._arch = dict(
            name="edsr",
            scale=scale,
            n_feats=n_feats,
            n_resblocks=n_resblocks,
            in_ch=in_ch,
            out_ch=out_ch,
            k=k,
            global_residual=self.global_residual,
            upsample_act=self.upsample_act,
        )
        self.head = default_conv(in_ch, n_feats, k)
        self.body = nn.Sequential(*[ResBlock(n_feats) for _ in range(n_resblocks)])
        self.tail = nn.Sequential(
            Upsampler(scale, n_feats, act=self.upsample_act),
            default_conv(n_feats, out_ch, 3)
        )

    def arch_config(self):
        return dict(self._arch)

    def forward(self, x):
        h = self.head(x)
        res = self.body(h) + h
        out = self.tail(res)
        if self.global_residual:
            base = x if self.scale == 1 else F.interpolate(
                x, scale_factor=self.scale, mode="bicubic", align_corners=False
            )
            out = base + out
        return out
