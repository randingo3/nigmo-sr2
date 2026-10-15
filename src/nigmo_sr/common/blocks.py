"""EDSR-style building blocks shared by EDSRLite, VSRNet, PropVSRNet and the
causal post-trunk refiner.

State-dict layout matters here: these modules are referenced by name in every
existing checkpoint (`body.0`, `body.2`, `tail.0.N`, `ups.N`, ...).
"""
import math

import torch.nn as nn


def default_conv(in_ch, out_ch, k=3, bias=True):
    p = k // 2
    return nn.Conv2d(in_ch, out_ch, k, padding=p, bias=bias)


class ResBlock(nn.Module):
    def __init__(self, n_feats, conv=default_conv, res_scale=0.1):
        super().__init__()
        self.body = nn.Sequential(
            conv(n_feats, n_feats, 3), nn.ReLU(inplace=True),
            conv(n_feats, n_feats, 3),
        )
        self.res_scale = res_scale

    def forward(self, x):
        return x + self.body(x) * self.res_scale


class Upsampler(nn.Sequential):
    """Conv + PixelShuffle upsampler.

    ``act`` adds a ReLU after every PixelShuffle. The original SISR models were
    trained without it and the VSR models with it; because the ReLU occupies a
    Sequential slot it changes parameter names from x4 upwards, so each model
    family must keep its own setting (SISR: ``act=False``, VSR: ``act=True``).

    ``scale=1`` is an identity with no parameters.
    """

    def __init__(self, scale, n_feats, conv=default_conv, act=False):
        m = []
        if scale == 1:
            m.append(nn.Identity())
        elif scale in (2, 4, 8):
            for _ in range(int(math.log2(scale))):
                m += [conv(n_feats, 4 * n_feats, 3), nn.PixelShuffle(2)]
                if act:
                    m.append(nn.ReLU(inplace=True))
        elif scale == 3:
            m += [conv(n_feats, 9 * n_feats, 3), nn.PixelShuffle(3)]
            if act:
                m.append(nn.ReLU(inplace=True))
        else:
            raise ValueError(f"Unsupported upsampling scale: {scale}")
        super().__init__(*m)
