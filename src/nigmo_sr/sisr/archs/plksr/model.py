"""Partial Large Kernel Network for Super-Resolution (PLKSR, ECCV 2024).

Full-resolution LR residual trunk combining:
  - Doubled Convolutional Channel Mixer (DCM: Conv3x3 -> GELU -> Conv1x1)
  - Partial Large Kernel Convolution (dense KxK conv on a channel fraction)
  - Element-wise Attention (EA: 1x1 sigmoid gating for spatially adaptive filtering)
  - Learnable per-channel residual scaling (LayerScale) for stable deep FP16 GAN training
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..blindsr_unet.layers import icnr_init_


class DCM(nn.Module):
    """Doubled Convolutional Channel Mixer: 3x3 expansion -> GELU -> 1x1 projection."""

    def __init__(self, dim: int, ccm_ratio: float = 2.0):
        super().__init__()
        hidden = max(dim, int(round(dim * ccm_ratio)))
        self.conv1 = nn.Conv2d(dim, hidden, kernel_size=3, stride=1, padding=1)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(hidden, dim, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.act(self.conv1(x)))


class PLKConv2d(nn.Module):
    """Partial Large Kernel Convolution: dense KxK conv on ``split_dim`` channels,
    identity bypass on the remaining ``dim - split_dim`` channels."""

    def __init__(self, dim: int, kernel_size: int = 17, split_ratio: float = 0.25):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"PLKConv2d kernel_size must be a positive odd integer, got {kernel_size}")
        split_dim = max(1, min(dim, int(round(dim * split_ratio))))
        self.dim = dim
        self.split_dim = split_dim
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(split_dim, split_dim, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.split_dim == self.dim:
            return self.conv(x)
        x_p, x_id = torch.split(x, [self.split_dim, self.dim - self.split_dim], dim=1)
        return torch.cat((self.conv(x_p), x_id), dim=1)


class ElementwiseAttention(nn.Module):
    """Per-pixel, per-channel 1x1 sigmoid gating (EA from PLKSR)."""

    def __init__(self, dim: int):
        super().__init__()
        self.f = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(self.f(x))


class PLKBlock(nn.Module):
    """Single PLKSR block: DCM -> PLKConv2d -> optional EA -> LayerScale residual."""

    def __init__(
        self,
        dim: int,
        kernel_size: int = 17,
        split_ratio: float = 0.25,
        ccm_ratio: float = 2.0,
        use_ea: bool = True,
        res_scale_init: float = 0.1,
    ):
        super().__init__()
        self.channel_mixer = DCM(dim, ccm_ratio=ccm_ratio)
        self.lk = PLKConv2d(dim, kernel_size=kernel_size, split_ratio=split_ratio)
        self.attn = ElementwiseAttention(dim) if use_ea else None
        self.res_scale = nn.Parameter(torch.full((1, dim, 1, 1), float(res_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.channel_mixer(x)
        y = self.lk(y)
        if self.attn is not None:
            y = self.attn(y)
        return x + y * self.res_scale


class PLKSR(nn.Module):
    """Partial Large Kernel Super-Resolution generator for x1 / x2 / x4 SISR."""

    def __init__(
        self,
        scale: int = 2,
        in_ch: int = 3,
        out_ch: int = 3,
        dim: int = 96,
        n_blocks: int = 28,
        kernel_size: int = 17,
        split_ratio: float = 0.25,
        ccm_ratio: float = 2.0,
        use_ea: bool = True,
        global_residual: bool = True,
        icnr_init: bool = False,
    ):
        super().__init__()
        if scale not in (1, 2, 4):
            raise ValueError(f"PLKSR scale must be 1, 2, or 4, got {scale}")
        self.scale = int(scale)
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.global_residual = bool(global_residual)
        self._arch = dict(
            name="plksr",
            scale=self.scale,
            in_ch=self.in_ch,
            out_ch=self.out_ch,
            dim=int(dim),
            n_blocks=int(n_blocks),
            kernel_size=int(kernel_size),
            split_ratio=float(split_ratio),
            ccm_ratio=float(ccm_ratio),
            use_ea=bool(use_ea),
            global_residual=self.global_residual,
        )

        self.head = nn.Conv2d(in_ch, dim, kernel_size=3, stride=1, padding=1)
        self.blocks = nn.ModuleList([
            PLKBlock(
                dim=dim,
                kernel_size=kernel_size,
                split_ratio=split_ratio,
                ccm_ratio=ccm_ratio,
                use_ea=use_ea,
            )
            for _ in range(n_blocks)
        ])
        self.body_tail = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1)

        if self.scale == 1:
            self.to_img = nn.Conv2d(dim, out_ch, kernel_size=3, stride=1, padding=1)
        else:
            up_conv = nn.Conv2d(dim, out_ch * (self.scale ** 2), kernel_size=3, stride=1, padding=1)
            if icnr_init:
                icnr_init_(up_conv, scale=self.scale)
            self.to_img = nn.Sequential(up_conv, nn.PixelShuffle(self.scale))

    def arch_config(self) -> dict:
        return dict(self._arch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.head(x)
        h = feat
        for blk in self.blocks:
            h = blk(h)
        h = self.body_tail(h) + feat
        out = self.to_img(h)
        if self.global_residual:
            base = x if self.scale == 1 else F.interpolate(
                x, scale_factor=self.scale, mode="bicubic", align_corners=False
            )
            out = out + base
        return out
