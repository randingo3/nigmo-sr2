"""Conditioned convolutional building blocks for BlindSRUNet."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.eps = eps

    def forward(self, x):
        # Fused per-pixel channel LayerNorm (accumulates stats in fp32 under AMP).
        c = x.shape[1]
        y = F.layer_norm(
            x.permute(0, 2, 3, 1),
            (c,),
            self.weight.view(c),
            self.bias.view(c),
            self.eps,
        )
        return y.permute(0, 3, 1, 2)


class FiLM(nn.Module):
    def __init__(self, cond_dim, channels):
        super().__init__()
        self.to_gamma_beta = nn.Linear(cond_dim, channels * 2)
        nn.init.zeros_(self.to_gamma_beta.weight)
        nn.init.zeros_(self.to_gamma_beta.bias)

    def forward(self, x, cond):
        gamma, beta = self.to_gamma_beta(cond).chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return x * (1.0 + gamma) + beta


class CondGatedDWBlock(nn.Module):
    def __init__(self, dim, cond_dim, expansion=2.0, kernel_size=5, dropout=0.0):
        super().__init__()
        hidden = int(dim * expansion)
        self.norm = LayerNorm2d(dim)
        self.film = FiLM(cond_dim, dim)
        self.pw1 = nn.Conv2d(dim, hidden * 2, 1)
        self.dw = nn.Conv2d(hidden * 2, hidden * 2, kernel_size, 1, kernel_size // 2, groups=hidden * 2)
        self.pw2 = nn.Conv2d(hidden, dim, 1)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.res_scale = nn.Parameter(torch.ones(1, dim, 1, 1) * 1e-2)

    def forward(self, x, cond):
        h = self.norm(x)
        h = self.film(h, cond)
        h = self.pw1(h)
        h = self.dw(h)
        a, b = h.chunk(2, dim=1)
        h = F.gelu(a) * b
        h = self.pw2(h)
        h = self.drop(h)
        return x + h * self.res_scale


class Downsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.op = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, 2, 1),
            nn.GELU(),
        )

    def forward(self, x):
        return self.op(x)


def icnr_init_(conv: nn.Conv2d, scale: int = 2) -> None:
    """ICNR initialization for PixelShuffle convs (suppresses checkerboard artifacts at init)."""
    out_ch, in_ch, kh, kw = conv.weight.shape
    sub_ch = out_ch // (scale * scale)
    if sub_ch * scale * scale != out_ch:
        return
    sub = torch.empty(sub_ch, in_ch, kh, kw, dtype=conv.weight.dtype, device=conv.weight.device)
    nn.init.kaiming_normal_(sub, nonlinearity="relu")
    sub = sub.repeat_interleave(scale * scale, dim=0)
    with torch.no_grad():
        conv.weight.copy_(sub)
        if conv.bias is not None:
            conv.bias.zero_()


class UpsampleFuse(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, icnr: bool = False):
        super().__init__()
        up_conv = nn.Conv2d(in_ch, out_ch * 4, 3, 1, 1)
        if icnr:
            icnr_init_(up_conv, scale=2)
        self.up = nn.Sequential(
            up_conv,
            nn.PixelShuffle(2),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(out_ch + skip_ch, out_ch, 1),
            nn.GELU(),
        )

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.fuse(x)


class CondStage(nn.Module):
    def __init__(self, dim, depth, cond_dim, expansion=2.0, kernel_size=5, dropout=0.0):
        super().__init__()
        self.blocks = nn.ModuleList([
            CondGatedDWBlock(dim, cond_dim, expansion=expansion, kernel_size=kernel_size, dropout=dropout)
            for _ in range(depth)
        ])

    def forward(self, x, cond):
        for blk in self.blocks:
            x = blk(x, cond)
        return x
