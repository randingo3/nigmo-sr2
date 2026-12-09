"""Windowed self-attention bottleneck for BlindSRUNet."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import CondGatedDWBlock, FiLM, LayerNorm2d


class WindowAttention2D(nn.Module):
    def __init__(self, dim, num_heads=8, window_size=8, qkv_bias=True, proj_drop=0.0):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        b, c, h, w = x.shape
        ws = self.window_size
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        if pad_h or pad_w:
            # Reflect padding requires pad < input size along each padded axis.
            pad_mode = "replicate" if (pad_h >= h or pad_w >= w) else "reflect"
            x = F.pad(x, (0, pad_w, 0, pad_h), mode=pad_mode)
        hp, wp = x.shape[-2:]
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.view(b, hp // ws, ws, wp // ws, ws, c).permute(0, 1, 3, 2, 4, 5).contiguous()
        nwin = (hp // ws) * (wp // ws)
        x = x.view(b * nwin, ws * ws, c)

        qkv = self.qkv(x).reshape(b * nwin, ws * ws, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        x = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        x = x.transpose(1, 2).reshape(b * nwin, ws * ws, c)
        x = self.proj_drop(self.proj(x))

        x = x.view(b, hp // ws, wp // ws, ws, ws, c).permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(b, hp, wp, c).permute(0, 3, 1, 2).contiguous()
        if pad_h or pad_w:
            x = x[:, :, :h, :w]
        return x


class BottleneckAttentionBlock(nn.Module):
    def __init__(self, dim, cond_dim, num_heads=8, window_size=8, expansion=2.0, dw_kernel_size=5, dropout=0.0):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.film1 = FiLM(cond_dim, dim)
        self.attn = WindowAttention2D(dim=dim, num_heads=num_heads, window_size=window_size, proj_drop=dropout)
        self.res_scale1 = nn.Parameter(torch.ones(1, dim, 1, 1) * 1e-2)
        self.ffn = CondGatedDWBlock(dim=dim, cond_dim=cond_dim, expansion=expansion, kernel_size=dw_kernel_size, dropout=dropout)

    def forward(self, x, cond):
        h = self.norm1(x)
        h = self.film1(h, cond)
        h = self.attn(h)
        x = x + h * self.res_scale1
        x = self.ffn(x, cond)
        return x


class AttnBottleneck(nn.Module):
    def __init__(self, dim, depth, cond_dim, num_heads=8, window_size=8, expansion=2.0, dw_kernel_size=5, dropout=0.0, attn_every=2):
        super().__init__()
        blocks = []
        for i in range(depth):
            if attn_every > 0 and (i % attn_every == 0):
                blocks.append(BottleneckAttentionBlock(dim, cond_dim, num_heads, window_size, expansion, dw_kernel_size=dw_kernel_size, dropout=dropout))
            else:
                blocks.append(CondGatedDWBlock(dim, cond_dim, expansion=expansion, kernel_size=dw_kernel_size, dropout=dropout))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x, cond):
        for blk in self.blocks:
            x = blk(x, cond)
        return x
