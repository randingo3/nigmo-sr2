"""BasicVSR++ building blocks.

Kept separate from common.blocks on purpose: different init (Kaiming x 0.1),
LeakyReLU, and parameter names that must match official BasicVSR++ weights.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


class ResidualBlockNoBN(nn.Module):
    def __init__(self, channels: int = 64, res_scale: float = 1.0):
        super().__init__()
        self.res_scale = float(res_scale)
        self.conv1 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.relu = nn.ReLU(inplace=True)

        # Match BasicSR/MMEditing ResidualBlockNoBN initialization: Kaiming
        # normal weights scaled by 0.1, zero bias. This keeps deep residual
        # backbones close to identity at initialization.
        for conv in (self.conv1, self.conv2):
            nn.init.kaiming_normal_(conv.weight)
            with torch.no_grad():
                conv.weight.mul_(0.1)
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.conv2(self.relu(self.conv1(x))) * self.res_scale
        return x + res


class ResidualBlocksWithInputConv(nn.Module):
    """Input projection + LeakyReLU + residual blocks, as used by BasicVSR++."""

    def __init__(self, in_channels: int, out_channels: int, num_blocks: int):
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, 3, 1, 1),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
        ]
        layers.extend(ResidualBlockNoBN(out_channels, res_scale=1.0) for _ in range(num_blocks))
        self.main = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x)


class PixelShufflePack(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, scale: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels * scale * scale, 3, 1, 1)
        self.shuffle = nn.PixelShuffle(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shuffle(self.conv(x))
