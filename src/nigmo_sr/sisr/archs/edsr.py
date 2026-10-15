"""EDSR-Lite: the original SISR baseline (kept for compatibility)."""
import torch.nn as nn

from ...common.blocks import ResBlock, Upsampler, default_conv


class EDSRLite(nn.Module):
    """
    Original baseline kept for compatibility.
    """
    def __init__(self, scale=2, n_feats=64, n_resblocks=8, in_ch=3, out_ch=3, k=3):
        super().__init__()
        self.scale = scale
        self._arch = dict(name="edsr", scale=scale, n_feats=n_feats, n_resblocks=n_resblocks,
                          in_ch=in_ch, out_ch=out_ch, k=k)
        self.head = default_conv(in_ch, n_feats, k)
        self.body = nn.Sequential(*[ResBlock(n_feats) for _ in range(n_resblocks)])
        self.tail = nn.Sequential(
            Upsampler(scale, n_feats, act=False),
            default_conv(n_feats, out_ch, 3)
        )

    def arch_config(self):
        return dict(self._arch)

    def forward(self, x):
        x = self.head(x)
        res = self.body(x) + x
        out = self.tail(res)
        return out
