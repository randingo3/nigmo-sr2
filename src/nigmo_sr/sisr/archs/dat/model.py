"""Dual Aggregation Transformer for Image Super-Resolution (DAT, ICCV 2023).

Alternates across blocks between:
  - Spatial-Window Self-Attention (SW-SA) with dual horizontal/vertical
    rectangular windows, Locally-Enhanced Positional Encoding (LePE), and
    Adaptive Interaction Module (AIM)
  - Global Channel-Wise Self-Attention (CW-SA) with transposed channel-axis
    attention across the full HxW feature map + AIM spatial interaction
  - Spatial-Gate Feed-Forward Network (SGFN)
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from ..blindsr_unet.layers import icnr_init_


def _rect_partition(x: torch.Tensor, h_sp: int, w_sp: int) -> torch.Tensor:
    """[B, C, H, W] -> [B * (H/h_sp) * (W/w_sp), h_sp * w_sp, C]."""
    B, C, H, W = x.shape
    x = x.view(B, C, H // h_sp, h_sp, W // w_sp, w_sp)
    return x.permute(0, 2, 4, 3, 5, 1).contiguous().view(-1, h_sp * w_sp, C)


def _rect_reverse(windows: torch.Tensor, h_sp: int, w_sp: int, H: int, W: int) -> torch.Tensor:
    """[B * nW, h_sp * w_sp, C] -> [B, C, H, W]."""
    nH, nW = H // h_sp, W // w_sp
    B = windows.shape[0] // (nH * nW)
    C = windows.shape[-1]
    x = windows.view(B, nH, nW, h_sp, w_sp, C)
    return x.permute(0, 5, 1, 3, 2, 4).contiguous().view(B, C, H, W)


class SGFN(nn.Module):
    """Spatial-Gate Feed-Forward Network (DAT, ICCV 2023)."""

    def __init__(self, dim: int, expansion_factor: float = 2.0):
        super().__init__()
        hidden = max(dim, int(round(dim * expansion_factor)))
        # Ensure even hidden width for exact 2-way split
        hidden = hidden + (hidden % 2)
        half = hidden // 2
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.dwconv = nn.Conv2d(half, half, kernel_size=3, stride=1, padding=1, groups=half)
        self.fc2 = nn.Linear(half, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, H, W, C]."""
        h = self.act(self.fc1(x))
        x1, x2 = h.chunk(2, dim=-1)
        x2_dw = self.dwconv(x2.permute(0, 3, 1, 2).contiguous()).permute(0, 2, 3, 1)
        return self.fc2(x1 * x2_dw)


class DualSpatialWindowAttention(nn.Module):
    """Dual rectangular spatial window self-attention (horizontal + vertical splits)
    with LePE and Adaptive Interaction Module (AIM)."""

    def __init__(self, dim: int, num_heads: int, split_size: Tuple[int, int] = (8, 32)):
        super().__init__()
        if num_heads < 2 or num_heads % 2 != 0:
            raise ValueError(f"DAT num_heads must be an even integer >= 2, got {num_heads}")
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.half_heads = num_heads // 2
        self.half_dim = dim // 2
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.split_size = (int(split_size[0]), int(split_size[1]))

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.lepe_h = nn.Conv2d(self.half_dim, self.half_dim, 3, 1, 1, groups=self.half_dim)
        self.lepe_v = nn.Conv2d(self.half_dim, self.half_dim, 3, 1, 1, groups=self.half_dim)

        # Adaptive Interaction Module (local conv + cross-branch channel/spatial gates)
        self.local_dw = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0),
        )
        mid = max(8, dim // 4)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, mid, 1),
            nn.GELU(),
            nn.Conv2d(mid, dim, 1),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(dim, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.proj = nn.Linear(dim, dim, bias=True)

    def _attend_branch(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        lepe_conv: nn.Module,
        h_sp: int,
        w_sp: int,
    ) -> torch.Tensor:
        """q, k, v: [B, half_dim, H, W] -> [B, half_dim, H, W]."""
        _, _, H, W = q.shape
        lepe = lepe_conv(v)

        q_w = _rect_partition(q, h_sp, w_sp)  # [BnW, N, C/2]
        k_w = _rect_partition(k, h_sp, w_sp)
        v_w = _rect_partition(v, h_sp, w_sp)
        BnW, N, _ = q_w.shape

        q_w = q_w.view(BnW, N, self.half_heads, self.head_dim).permute(0, 2, 1, 3)
        k_w = k_w.view(BnW, N, self.half_heads, self.head_dim).permute(0, 2, 1, 3)
        v_w = v_w.view(BnW, N, self.half_heads, self.head_dim).permute(0, 2, 1, 3)

        out = F.scaled_dot_product_attention(q_w, k_w, v_w, scale=self.scale)
        out = out.transpose(1, 2).reshape(BnW, N, self.half_dim)
        return _rect_reverse(out, h_sp, w_sp, H, W) + lepe

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, H, W, C] where H and W are divisible by both split_size entries."""
        B, H, W, C = x.shape
        sh, sw = self.split_size
        qkv = self.qkv(x).reshape(B, H, W, 3, C).permute(3, 0, 4, 1, 2).contiguous()
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, C, H, W]

        # Local conv branch on V for AIM interaction
        conv_v = self.local_dw(v)

        # Dual rectangular spatial attention: [sh, sw] and [sw, sh]
        q_h, q_v = q.chunk(2, dim=1)
        k_h, k_v = k.chunk(2, dim=1)
        v_h, v_v = v.chunk(2, dim=1)
        attn_h = self._attend_branch(q_h, k_h, v_h, self.lepe_h, sh, sw)
        attn_v = self._attend_branch(q_v, k_v, v_v, self.lepe_v, sw, sh)
        attn = torch.cat([attn_h, attn_v], dim=1)

        # Adaptive Interaction Module: bidirectional channel & spatial modulation
        fused = attn * self.channel_gate(conv_v) + conv_v * self.spatial_gate(attn)
        return self.proj(fused.permute(0, 2, 3, 1).contiguous())


class AdaptiveChannelAttention(nn.Module):
    """Global transposed channel-wise self-attention across the entire HxW map + AIM."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3)

        # AIM spatial interaction branch
        self.local_dw = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0),
        )
        mid = max(8, dim // 4)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, mid, 1),
            nn.GELU(),
            nn.Conv2d(mid, dim, 1),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(dim, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, H, W, C]."""
        B, H, W, C = x.shape
        qkv = self.qkv(x).permute(0, 3, 1, 2).contiguous()  # [B, 3C, H, W]
        qkv = self.qkv_dw(qkv)
        q, k, v = qkv.chunk(3, dim=1)  # each [B, C, H, W]

        conv_v = self.local_dw(v)

        # Global channel attention in float32 for FP16 numerical stability
        N = H * W
        q_f = F.normalize(q.float().view(B, self.num_heads, self.head_dim, N), dim=-1)
        k_f = F.normalize(k.float().view(B, self.num_heads, self.head_dim, N), dim=-1)
        v_f = v.float().view(B, self.num_heads, self.head_dim, N)

        attn = torch.matmul(q_f, k_f.transpose(-2, -1)) * self.temperature.float()  # [B, h, d, d]
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v_f).view(B, C, H, W).to(dtype=x.dtype)

        fused = out * self.channel_gate(conv_v) + conv_v * self.spatial_gate(out)
        return self.proj(fused.permute(0, 2, 3, 1).contiguous())


class DATBlock(nn.Module):
    """Single DAT block: either Spatial-Window Attention or Global Channel Attention + SGFN."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        split_size: Tuple[int, int] = (8, 32),
        expansion_factor: float = 2.0,
        branch_mode: str = "spatial",
    ):
        super().__init__()
        self.branch_mode = branch_mode
        self.norm1 = nn.LayerNorm(dim)
        if branch_mode == "spatial":
            self.attn = DualSpatialWindowAttention(dim, num_heads=num_heads, split_size=split_size)
        elif branch_mode == "channel":
            self.attn = AdaptiveChannelAttention(dim, num_heads=num_heads)
        else:
            raise ValueError(f"Unknown DAT branch_mode: {branch_mode!r}")
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = SGFN(dim, expansion_factor=expansion_factor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class ResidualGroup(nn.Module):
    """Stack of alternating Spatial-Window and Global-Channel DATBlocks + 3x3 conv skip."""

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        split_size: Tuple[int, int] = (8, 32),
        expansion_factor: float = 2.0,
    ):
        super().__init__()
        self.blocks = nn.ModuleList([
            DATBlock(
                dim=dim,
                num_heads=num_heads,
                split_size=split_size,
                expansion_factor=expansion_factor,
                branch_mode="spatial" if (i % 2 == 0) else "channel",
            )
            for i in range(depth)
        ])
        self.conv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = blk(h)
        h = self.conv(h.permute(0, 3, 1, 2).contiguous()).permute(0, 2, 3, 1)
        return x + h


class DAT(nn.Module):
    """Dual Aggregation Transformer for x1 / x2 / x4 SISR."""

    def __init__(
        self,
        scale: int = 2,
        in_ch: int = 3,
        out_ch: int = 3,
        embed_dim: int = 144,
        depths: Sequence[int] = (6, 6, 6, 6, 6, 6),
        num_heads: Sequence[int] = (6, 6, 6, 6, 6, 6),
        split_size: Tuple[int, int] = (8, 32),
        expansion_factor: float = 2.0,
        global_residual: bool = True,
        icnr_init: bool = False,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        if scale not in (1, 2, 4):
            raise ValueError(f"DAT scale must be 1, 2, or 4, got {scale}")
        if len(depths) != len(num_heads):
            raise ValueError("depths and num_heads must have the same length")
        self.scale = int(scale)
        self.split_size = (int(split_size[0]), int(split_size[1]))
        self.pad_lcm = math.lcm(self.split_size[0], self.split_size[1])
        self.global_residual = bool(global_residual)
        self.use_checkpoint = bool(use_checkpoint)
        self._arch = dict(
            name="dat",
            scale=self.scale,
            in_ch=int(in_ch),
            out_ch=int(out_ch),
            embed_dim=int(embed_dim),
            depths=[int(d) for d in depths],
            num_heads=[int(h) for h in num_heads],
            split_size=[self.split_size[0], self.split_size[1]],
            expansion_factor=float(expansion_factor),
            global_residual=self.global_residual,
        )

        self.conv_first = nn.Conv2d(in_ch, embed_dim, kernel_size=3, stride=1, padding=1)
        self.groups = nn.ModuleList([
            ResidualGroup(
                dim=embed_dim,
                depth=int(d),
                num_heads=int(nh),
                split_size=self.split_size,
                expansion_factor=expansion_factor,
            )
            for d, nh in zip(depths, num_heads)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1)

        num_feat = max(64, embed_dim // 2)
        self.conv_before_upsample = nn.Sequential(
            nn.Conv2d(embed_dim, num_feat, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        up_layers = []
        if self.scale > 1:
            for _ in range(int(math.log2(self.scale))):
                conv_up = nn.Conv2d(num_feat, num_feat * 4, kernel_size=3, stride=1, padding=1)
                if icnr_init:
                    icnr_init_(conv_up, scale=2)
                up_layers.extend([conv_up, nn.PixelShuffle(2), nn.LeakyReLU(0.2, inplace=True)])
        self.upsample = nn.Sequential(*up_layers)
        self.conv_last = nn.Conv2d(num_feat, out_ch, kernel_size=3, stride=1, padding=1)

    def arch_config(self) -> dict:
        return dict(self._arch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, H_in, W_in = x.shape
        m = self.pad_lcm
        pad_h = (m - H_in % m) % m
        pad_w = (m - W_in % m) % m
        if pad_h or pad_w:
            mode = "replicate" if (pad_h >= H_in or pad_w >= W_in) else "reflect"
            x_pad = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
        else:
            x_pad = x

        feat0 = self.conv_first(x_pad)
        h = feat0.permute(0, 2, 3, 1).contiguous()  # [B, H, W, C]

        for grp in self.groups:
            if self.use_checkpoint and self.training:
                h = grad_checkpoint(grp, h, use_reentrant=False)
            else:
                h = grp(h)

        h = self.norm(h).permute(0, 3, 1, 2).contiguous()
        h = self.conv_after_body(h) + feat0
        h = self.conv_before_upsample(h)
        h = self.upsample(h)
        out = self.conv_last(h)

        if self.global_residual:
            base = x_pad if self.scale == 1 else F.interpolate(
                x_pad, scale_factor=self.scale, mode="bicubic", align_corners=False
            )
            out = out + base

        return out[:, :, : H_in * self.scale, : W_in * self.scale]
