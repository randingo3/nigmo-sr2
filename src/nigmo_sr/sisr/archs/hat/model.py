"""Hybrid Attention Transformer for Image Super-Resolution (HAT, CVPR 2023).

Combines:
  - Hybrid Attention Blocks (HAB): parallel W-MSA / SW-MSA (with 2D RPB via
    ``F.scaled_dot_product_attention``) and Channel Attention Blocks (CAB)
  - Overlapping Cross-Attention Blocks (OCAB) at the end of every Residual
    Hybrid Attention Group (RHAG) for cross-window pixel activation
  - Arbitrary-resolution reflection/replicate padding so any HxW works cleanly
  - Optional gradient checkpointing per RHAG and ICNR PixelShuffle upsampling
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from ..blindsr_unet.layers import icnr_init_


def _window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """[B, H, W, C] -> [B * nW, window_size * window_size, C]."""
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size * window_size, C)


def _window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    """[B * nW, window_size * window_size, C] -> [B, H, W, C]."""
    B = windows.shape[0] // ((H // window_size) * (W // window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


def _rpb_index(ws_q: int, ws_kv: int) -> torch.Tensor:
    """2D relative position index mapping query grid (ws_q x ws_q) to kv grid (ws_kv x ws_kv).

    For standard self-attention (ws_q == ws_kv == M), produces the classic Swin
    table index in [0, (2M-1)^2). For OCAB (ws_kv > ws_q), aligns centers so the
    query window sits in the middle of the overlapping kv window.
    """
    offset = (ws_kv - ws_q) // 2
    coords_q = torch.stack(
        torch.meshgrid(torch.arange(ws_q) + offset, torch.arange(ws_q) + offset, indexing="ij")
    ).flatten(1)  # [2, ws_q^2]
    coords_kv = torch.stack(
        torch.meshgrid(torch.arange(ws_kv), torch.arange(ws_kv), indexing="ij")
    ).flatten(1)  # [2, ws_kv^2]
    rel = coords_q[:, :, None] - coords_kv[:, None, :]  # [2, Nq, Nkv]
    rel = rel.permute(1, 2, 0).contiguous()
    # Range of each coordinate delta: [offset - (ws_kv - 1), offset + ws_q - 1]
    min_d = offset - (ws_kv - 1)
    span = ws_q + ws_kv - 1
    rel[:, :, 0] -= min_d
    rel[:, :, 1] -= min_d
    rel[:, :, 0] *= span
    return rel.sum(-1)  # [Nq, Nkv]


def _make_shift_mask(H: int, W: int, window_size: int, shift_size: int, device: torch.device) -> torch.Tensor:
    img_mask = torch.zeros((1, H, W, 1), device=device, dtype=torch.int32)
    h_slices = (slice(0, -window_size), slice(-window_size, -shift_size), slice(-shift_size, None))
    w_slices = (slice(0, -window_size), slice(-window_size, -shift_size), slice(-shift_size, None))
    cnt = 0
    for h in h_slices:
        for w in w_slices:
            img_mask[:, h, w, :] = cnt
            cnt += 1
    mask_windows = _window_partition(img_mask, window_size).squeeze(-1)  # [nW, N]
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)  # [nW, N, N]
    return attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)


class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, dim: int, squeeze_factor: int = 16):
        super().__init__()
        mid = max(4, dim // max(1, squeeze_factor))
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, mid, 1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, dim, 1, padding=0),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class CAB(nn.Module):
    """Channel Attention Block (parallel conv + SE branch inside HAB)."""

    def __init__(self, dim: int, compress_ratio: int = 3, squeeze_factor: int = 30):
        super().__init__()
        mid = max(8, dim // max(1, compress_ratio))
        self.cab = nn.Sequential(
            nn.Conv2d(dim, mid, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(mid, dim, 3, 1, 1),
            ChannelAttention(dim, squeeze_factor=squeeze_factor),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cab(x)


class Mlp(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 2.0):
        super().__init__()
        hidden = max(dim, int(round(dim * mlp_ratio)))
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class WindowAttention(nn.Module):
    """Multi-head window self-attention with 2D relative position bias using SDPA."""

    def __init__(self, dim: int, window_size: int, num_heads: int):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        span = 2 * window_size - 1
        self.relative_position_bias_table = nn.Parameter(torch.zeros(span * span, num_heads))
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.register_buffer("relative_position_index", _rpb_index(window_size, window_size), persistent=False)

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor, shift_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        BnW, N, C = x.shape
        qkv = self.qkv(x).reshape(BnW, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        rpb = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(N, N, self.num_heads)
        rpb = rpb.permute(2, 0, 1).unsqueeze(0).to(dtype=q.dtype)  # [1, heads, N, N]

        if shift_mask is not None:
            nW = shift_mask.shape[0]
            B = BnW // nW
            attn_bias = rpb + shift_mask.unsqueeze(1).to(dtype=q.dtype)  # [nW, heads, N, N]
            q = q.view(B, nW, self.num_heads, N, self.head_dim).reshape(B * nW, self.num_heads, N, self.head_dim)
            k = k.view(B, nW, self.num_heads, N, self.head_dim).reshape(B * nW, self.num_heads, N, self.head_dim)
            v = v.view(B, nW, self.num_heads, N, self.head_dim).reshape(B * nW, self.num_heads, N, self.head_dim)
            attn_bias = attn_bias.repeat(B, 1, 1, 1)
        else:
            attn_bias = rpb

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, scale=self.scale)
        out = out.transpose(1, 2).reshape(BnW, N, C)
        return self.proj(out)


class HAB(nn.Module):
    """Hybrid Attention Block: parallel W-MSA/SW-MSA + CAB, followed by MLP."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 8,
        shift_size: int = 0,
        mlp_ratio: float = 2.0,
        compress_ratio: int = 3,
        squeeze_factor: int = 30,
        cab_scale: float = 0.01,
    ):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size
        self.cab_scale = float(cab_scale)

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size=window_size, num_heads=num_heads)
        self.conv_block = CAB(dim, compress_ratio=compress_ratio, squeeze_factor=squeeze_factor)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, mlp_ratio=mlp_ratio)

    def forward(self, x: torch.Tensor, shift_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: [B, H, W, C] where H and W are multiples of window_size."""
        B, H, W, C = x.shape
        shortcut = x
        x_norm = self.norm1(x)

        # Parallel CAB branch in NCHW
        conv_x = self.conv_block(x_norm.permute(0, 3, 1, 2).contiguous()).permute(0, 2, 3, 1)

        # Window / Shifted-Window MSA branch
        if self.shift_size > 0:
            shifted = torch.roll(x_norm, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_windows = self.attn(_window_partition(shifted, self.window_size), shift_mask=shift_mask)
            attn_x = torch.roll(_window_reverse(attn_windows, self.window_size, H, W),
                                shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            attn_windows = self.attn(_window_partition(x_norm, self.window_size), shift_mask=None)
            attn_x = _window_reverse(attn_windows, self.window_size, H, W)

        x = shortcut + attn_x + conv_x * self.cab_scale
        x = x + self.mlp(self.norm2(x))
        return x


class OCAB(nn.Module):
    """Overlapping Cross-Attention Block (CVPR 2023 HAT): non-overlapping M x M queries
    attending to overlapping M_o x M_o keys/values across window borders."""

    def __init__(
        self,
        dim: int,
        window_size: int = 8,
        overlap_ratio: float = 0.5,
        num_heads: int = 6,
        mlp_ratio: float = 2.0,
    ):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.overlap_ratio = float(overlap_ratio)
        # Ensure (overlap_win_size - window_size) is even for symmetric padding
        pad_each = max(1, int(round(window_size * overlap_ratio / 2.0)))
        self.overlap_pad = pad_each
        self.overlap_win_size = window_size + 2 * pad_each
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

        span = self.window_size + self.overlap_win_size - 1
        self.relative_position_bias_table = nn.Parameter(torch.zeros(span * span, num_heads))
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.register_buffer(
            "relative_position_index",
            _rpb_index(self.window_size, self.overlap_win_size),
            persistent=False,
        )

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, mlp_ratio=mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, H, W, C] where H and W are multiples of window_size."""
        B, H, W, C = x.shape
        shortcut = x
        x_norm = self.norm1(x)

        qkv = self.qkv(x_norm).reshape(B, H, W, 3, C).permute(3, 0, 4, 1, 2)  # [3, B, C, H, W]
        q_map, k_map, v_map = qkv[0], qkv[1], qkv[2]

        # Non-overlapping query windows: [B * nW, M^2, C]
        q = _window_partition(q_map.permute(0, 2, 3, 1).contiguous(), self.window_size)
        BnW, Nq, _ = q.shape
        q = q.reshape(BnW, Nq, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # Overlapping key/value windows via unfold: [B, C * Mo^2, nW] -> [B * nW, heads, Mo^2, head_dim]
        Mo = self.overlap_win_size
        Nkv = Mo * Mo
        kv = torch.cat([k_map, v_map], dim=1)  # [B, 2C, H, W]
        kv_unfold = F.unfold(kv, kernel_size=Mo, stride=self.window_size, padding=self.overlap_pad)
        nW = kv_unfold.shape[-1]
        kv_unfold = kv_unfold.view(B, 2, C, Nkv, nW).permute(1, 0, 4, 3, 2).contiguous()
        kv_unfold = kv_unfold.view(2, B * nW, Nkv, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        k, v = kv_unfold[0], kv_unfold[1]

        rpb = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(Nq, Nkv, self.num_heads)
        rpb = rpb.permute(2, 0, 1).unsqueeze(0).to(dtype=q.dtype)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=rpb, scale=self.scale)
        out = out.transpose(1, 2).reshape(BnW, Nq, C)
        out = self.proj(out)
        out = _window_reverse(out, self.window_size, H, W)

        x = shortcut + out
        x = x + self.mlp(self.norm2(x))
        return x


class RHAG(nn.Module):
    """Residual Hybrid Attention Group: stack of HABs + 1 OCAB + 3x3 conv residual."""

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: int = 8,
        mlp_ratio: float = 2.0,
        overlap_ratio: float = 0.5,
        compress_ratio: int = 3,
        squeeze_factor: int = 30,
        cab_scale: float = 0.01,
    ):
        super().__init__()
        self.blocks = nn.ModuleList([
            HAB(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else (window_size // 2),
                mlp_ratio=mlp_ratio,
                compress_ratio=compress_ratio,
                squeeze_factor=squeeze_factor,
                cab_scale=cab_scale,
            )
            for i in range(depth)
        ])
        self.overlap_attn = OCAB(
            dim=dim,
            window_size=window_size,
            overlap_ratio=overlap_ratio,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
        )
        self.conv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor, shift_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: [B, H, W, C]."""
        h = x
        for blk in self.blocks:
            h = blk(h, shift_mask=shift_mask if blk.shift_size > 0 else None)
        h = self.overlap_attn(h)
        h = self.conv(h.permute(0, 3, 1, 2).contiguous()).permute(0, 2, 3, 1)
        return x + h


class HAT(nn.Module):
    """Hybrid Attention Transformer for x1 / x2 / x4 SISR."""

    def __init__(
        self,
        scale: int = 2,
        in_ch: int = 3,
        out_ch: int = 3,
        embed_dim: int = 144,
        depths: Sequence[int] = (6, 6, 6, 6, 6, 6),
        num_heads: Sequence[int] = (6, 6, 6, 6, 6, 6),
        window_size: int = 8,
        mlp_ratio: float = 2.0,
        overlap_ratio: float = 0.5,
        compress_ratio: int = 3,
        squeeze_factor: int = 30,
        cab_scale: float = 0.01,
        global_residual: bool = True,
        icnr_init: bool = False,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        if scale not in (1, 2, 4):
            raise ValueError(f"HAT scale must be 1, 2, or 4, got {scale}")
        if len(depths) != len(num_heads):
            raise ValueError("depths and num_heads must have the same length")
        self.scale = int(scale)
        self.window_size = int(window_size)
        self.global_residual = bool(global_residual)
        self.use_checkpoint = bool(use_checkpoint)
        self._arch = dict(
            name="hat",
            scale=self.scale,
            in_ch=int(in_ch),
            out_ch=int(out_ch),
            embed_dim=int(embed_dim),
            depths=[int(d) for d in depths],
            num_heads=[int(h) for h in num_heads],
            window_size=int(window_size),
            mlp_ratio=float(mlp_ratio),
            overlap_ratio=float(overlap_ratio),
            compress_ratio=int(compress_ratio),
            squeeze_factor=int(squeeze_factor),
            cab_scale=float(cab_scale),
            global_residual=self.global_residual,
        )

        self.conv_first = nn.Conv2d(in_ch, embed_dim, kernel_size=3, stride=1, padding=1)
        self.groups = nn.ModuleList([
            RHAG(
                dim=embed_dim,
                depth=int(d),
                num_heads=int(nh),
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                overlap_ratio=overlap_ratio,
                compress_ratio=compress_ratio,
                squeeze_factor=squeeze_factor,
                cab_scale=cab_scale,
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

        self._mask_cache: dict[Tuple[int, int, str], torch.Tensor] = {}

    def arch_config(self) -> dict:
        return dict(self._arch)

    def _get_shift_mask(self, H: int, W: int, device: torch.device) -> torch.Tensor:
        key = (H, W, str(device))
        m = self._mask_cache.get(key)
        if m is None or m.device != device:
            m = _make_shift_mask(H, W, self.window_size, self.window_size // 2, device)
            if len(self._mask_cache) > 16:
                self._mask_cache.clear()
            self._mask_cache[key] = m
        return m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, H_in, W_in = x.shape
        ws = self.window_size
        pad_h = (ws - H_in % ws) % ws
        pad_w = (ws - W_in % ws) % ws
        if pad_h or pad_w:
            mode = "replicate" if (pad_h >= H_in or pad_w >= W_in) else "reflect"
            x_pad = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
        else:
            x_pad = x

        _, _, H, W = x_pad.shape
        feat0 = self.conv_first(x_pad)
        h = feat0.permute(0, 2, 3, 1).contiguous()  # [B, H, W, C]

        shift_mask = self._get_shift_mask(H, W, x.device)
        for grp in self.groups:
            if self.use_checkpoint and self.training:
                h = grad_checkpoint(grp, h, shift_mask, use_reentrant=False)
            else:
                h = grp(h, shift_mask=shift_mask)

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
