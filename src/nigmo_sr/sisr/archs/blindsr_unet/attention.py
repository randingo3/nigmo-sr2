"""Windowed self-attention bottleneck for BlindSRUNet (with opt-in SW-MSA & 2D RPB)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import CondGatedDWBlock, FiLM, LayerNorm2d


def _build_relative_position_index(ws: int) -> torch.Tensor:
    coords_h = torch.arange(ws)
    coords_w = torch.arange(ws)
    coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))  # [2, ws, ws]
    coords_flat = coords.flatten(1)  # [2, ws*ws]
    rel = coords_flat[:, :, None] - coords_flat[:, None, :]  # [2, N, N]
    rel = rel.permute(1, 2, 0).contiguous()  # [N, N, 2]
    rel[:, :, 0] += ws - 1
    rel[:, :, 1] += ws - 1
    rel[:, :, 0] *= 2 * ws - 1
    return rel.sum(-1)  # [N, N]


def _build_shift_mask(hp: int, wp: int, ws: int, shift: int, device, dtype) -> torch.Tensor:
    """Standard Swin Transformer mask preventing rolled boundary tokens from cross-attending."""
    img_mask = torch.zeros((1, hp, wp, 1), device=device, dtype=torch.int32)
    h_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
    w_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
    cnt = 0
    for hs in h_slices:
        for ws_sl in w_slices:
            img_mask[:, hs, ws_sl, :] = cnt
            cnt += 1
    # Partition into windows: [nwin, ws*ws]
    mask_windows = img_mask.view(1, hp // ws, ws, wp // ws, ws, 1)
    mask_windows = mask_windows.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws * ws)
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)  # [nwin, N, N]
    return attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0).to(dtype=dtype)


class WindowAttention2D(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        window_size=8,
        qkv_bias=True,
        proj_drop=0.0,
        shift_size=0,
        use_rpb=False,
    ):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = int(shift_size)
        self.use_rpb = bool(use_rpb)
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        if self.use_rpb:
            table_len = (2 * window_size - 1) * (2 * window_size - 1)
            self.relative_position_bias_table = nn.Parameter(torch.zeros(table_len, num_heads))
            nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
            self.register_buffer("relative_position_index", _build_relative_position_index(window_size), persistent=False)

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

        # Disable cyclic shift if padded feature map is only 1 window in either axis.
        shift = self.shift_size if (self.shift_size > 0 and hp > ws and wp > ws) else 0
        if shift > 0:
            x = torch.roll(x, shifts=(-shift, -shift), dims=(2, 3))

        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.view(b, hp // ws, ws, wp // ws, ws, c).permute(0, 1, 3, 2, 4, 5).contiguous()
        nwin = (hp // ws) * (wp // ws)
        x = x.view(b * nwin, ws * ws, c)

        qkv = self.qkv(x).reshape(b * nwin, ws * ws, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn_bias = None
        if self.use_rpb:
            rpb = self.relative_position_bias_table[self.relative_position_index.view(-1)]
            rpb = rpb.view(ws * ws, ws * ws, self.num_heads).permute(2, 0, 1).contiguous()  # [H, N, N]
            attn_bias = rpb.unsqueeze(0).to(dtype=q.dtype)  # [1, H, N, N]

        if shift > 0:
            smask = _build_shift_mask(hp, wp, ws, shift, x.device, q.dtype)  # [nwin, N, N]
            smask = smask.unsqueeze(1).repeat(b, 1, 1, 1)  # [b*nwin, 1, N, N]
            attn_bias = smask if attn_bias is None else (attn_bias + smask)

        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, scale=self.scale)
        x = x.transpose(1, 2).reshape(b * nwin, ws * ws, c)
        x = self.proj_drop(self.proj(x))

        x = x.view(b, hp // ws, wp // ws, ws, ws, c).permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(b, hp, wp, c).permute(0, 3, 1, 2).contiguous()
        if shift > 0:
            x = torch.roll(x, shifts=(shift, shift), dims=(2, 3))
        if pad_h or pad_w:
            x = x[:, :, :h, :w]
        return x


class BottleneckAttentionBlock(nn.Module):
    def __init__(
        self,
        dim,
        cond_dim,
        num_heads=8,
        window_size=8,
        expansion=2.0,
        dw_kernel_size=5,
        dropout=0.0,
        shift_size=0,
        use_rpb=False,
    ):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.film1 = FiLM(cond_dim, dim)
        self.attn = WindowAttention2D(
            dim=dim,
            num_heads=num_heads,
            window_size=window_size,
            proj_drop=dropout,
            shift_size=shift_size,
            use_rpb=use_rpb,
        )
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
    def __init__(
        self,
        dim,
        depth,
        cond_dim,
        num_heads=8,
        window_size=8,
        expansion=2.0,
        dw_kernel_size=5,
        dropout=0.0,
        attn_every=2,
        use_shifted_window=False,
        use_rpb=False,
    ):
        super().__init__()
        blocks = []
        attn_idx = 0
        for i in range(depth):
            if attn_every > 0 and (i % attn_every == 0):
                shift = (window_size // 2) if (use_shifted_window and (attn_idx % 2 == 1)) else 0
                attn_idx += 1
                blocks.append(
                    BottleneckAttentionBlock(
                        dim,
                        cond_dim,
                        num_heads,
                        window_size,
                        expansion,
                        dw_kernel_size=dw_kernel_size,
                        dropout=dropout,
                        shift_size=shift,
                        use_rpb=use_rpb,
                    )
                )
            else:
                blocks.append(CondGatedDWBlock(dim, cond_dim, expansion=expansion, kernel_size=dw_kernel_size, dropout=dropout))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x, cond):
        for blk in self.blocks:
            x = blk(x, cond)
        return x
