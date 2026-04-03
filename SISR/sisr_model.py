import math
import torch
import torch.nn as nn
import torch.nn.functional as F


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
        res = self.body(x).mul(self.res_scale)
        return x + res


class Upsampler(nn.Sequential):
    def __init__(self, scale, n_feats, conv=default_conv):
        m = []
        if scale == 1:
            m.append(nn.Identity())
        elif scale in (2, 4):
            for _ in range(int(scale).bit_length() - 1):
                m += [conv(n_feats, 4 * n_feats, 3), nn.PixelShuffle(2)]
        else:
            raise ValueError("Scale must be 1, 2, or 4")
        super().__init__(*m)


class EDSRLite(nn.Module):
    """
    Original baseline kept for compatibility.
    """
    def __init__(self, scale=2, n_feats=64, n_resblocks=8, in_ch=3, out_ch=3, k=3):
        super().__init__()
        self.scale = scale
        self.head = default_conv(in_ch, n_feats, k)
        self.body = nn.Sequential(*[ResBlock(n_feats) for _ in range(n_resblocks)])
        self.tail = nn.Sequential(
            Upsampler(scale, n_feats),
            default_conv(n_feats, out_ch, 3)
        )

    def forward(self, x):
        x = self.head(x)
        res = self.body(x) + x
        out = self.tail(res)
        return out


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight + self.bias


class DegradationEncoder(nn.Module):
    def __init__(self, in_ch=3, base_ch=32, embed_dim=256):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, 1, 1), nn.GELU(),
            nn.Conv2d(base_ch, base_ch, 3, 2, 1), nn.GELU(),
            nn.Conv2d(base_ch, base_ch * 2, 3, 2, 1), nn.GELU(),
            nn.Conv2d(base_ch * 2, base_ch * 4, 3, 2, 1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(base_ch * 4, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, x):
        x = self.body(x)
        return self.proj(x)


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
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        hp, wp = x.shape[-2:]
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.view(b, hp // ws, ws, wp // ws, ws, c).permute(0, 1, 3, 2, 4, 5).contiguous()
        nwin = (hp // ws) * (wp // ws)
        x = x.view(b * nwin, ws * ws, c)

        qkv = self.qkv(x).reshape(b * nwin, ws * ws, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(b * nwin, ws * ws, c)
        x = self.proj_drop(self.proj(x))

        x = x.view(b, hp // ws, wp // ws, ws, ws, c).permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(b, hp, wp, c).permute(0, 3, 1, 2).contiguous()
        if pad_h or pad_w:
            x = x[:, :, :h, :w]
        return x


class BottleneckAttentionBlock(nn.Module):
    def __init__(self, dim, cond_dim, num_heads=8, window_size=8, expansion=2.0, dropout=0.0):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.film1 = FiLM(cond_dim, dim)
        self.attn = WindowAttention2D(dim=dim, num_heads=num_heads, window_size=window_size, proj_drop=dropout)
        self.res_scale1 = nn.Parameter(torch.ones(1, dim, 1, 1) * 1e-2)
        self.ffn = CondGatedDWBlock(dim=dim, cond_dim=cond_dim, expansion=expansion, kernel_size=5, dropout=dropout)

    def forward(self, x, cond):
        h = self.norm1(x)
        h = self.film1(h, cond)
        h = self.attn(h)
        x = x + h * self.res_scale1
        x = self.ffn(x, cond)
        return x


class Downsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.op = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, 2, 1),
            nn.GELU(),
        )

    def forward(self, x):
        return self.op(x)


class UpsampleFuse(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.Sequential(
            nn.Conv2d(in_ch, out_ch * 4, 3, 1, 1),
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


class AttnBottleneck(nn.Module):
    def __init__(self, dim, depth, cond_dim, num_heads=8, window_size=8, expansion=2.0, dropout=0.0, attn_every=2):
        super().__init__()
        blocks = []
        for i in range(depth):
            if attn_every > 0 and (i % attn_every == 0):
                blocks.append(BottleneckAttentionBlock(dim, cond_dim, num_heads, window_size, expansion, dropout))
            else:
                blocks.append(CondGatedDWBlock(dim, cond_dim, expansion=expansion, kernel_size=5, dropout=dropout))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x, cond):
        for blk in self.blocks:
            x = blk(x, cond)
        return x


class BlindSRUNet(nn.Module):
    def __init__(
        self,
        scale=2,
        in_ch=3,
        out_ch=3,
        base_ch=128,
        ch_mults=(1, 2, 4),
        enc_depths=(4, 6, 8),
        bottleneck_depth=12,
        dec_depths=(6, 4),
        cond_dim=256,
        expansion=2.0,
        dw_kernel_size=5,
        attn_heads=8,
        attn_window=8,
        attn_every=2,
        dropout=0.0,
        upsample_mode="pixelshuffle",
    ):
        super().__init__()
        if scale not in (1, 2, 4):
            raise ValueError("scale must be 1, 2, or 4")
        if len(ch_mults) != 3 or len(enc_depths) != 3 or len(dec_depths) != 2:
            raise ValueError("Expected ch_mults len=3, enc_depths len=3, dec_depths len=2")
        self.scale = scale
        self.upsample_mode = upsample_mode

        dims = [base_ch * m for m in ch_mults]
        self.deg_encoder = DegradationEncoder(in_ch=in_ch, base_ch=max(16, base_ch // 4), embed_dim=cond_dim)

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, dims[0], 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(dims[0], dims[0], 3, 1, 1),
        )

        self.enc1 = CondStage(dims[0], enc_depths[0], cond_dim, expansion, dw_kernel_size, dropout)
        self.down1 = Downsample(dims[0], dims[1])
        self.enc2 = CondStage(dims[1], enc_depths[1], cond_dim, expansion, dw_kernel_size, dropout)
        self.down2 = Downsample(dims[1], dims[2])
        self.enc3 = CondStage(dims[2], enc_depths[2], cond_dim, expansion, dw_kernel_size, dropout)

        self.bottleneck = AttnBottleneck(
            dims[2], bottleneck_depth, cond_dim,
            num_heads=attn_heads, window_size=attn_window,
            expansion=expansion, dropout=dropout, attn_every=attn_every,
        )

        self.up2 = UpsampleFuse(dims[2], dims[1], dims[1])
        self.dec2 = CondStage(dims[1], dec_depths[0], cond_dim, expansion, dw_kernel_size, dropout)
        self.up1 = UpsampleFuse(dims[1], dims[0], dims[0])
        self.dec1 = CondStage(dims[0], dec_depths[1], cond_dim, expansion, dw_kernel_size, dropout)

        self.pre_out = nn.Sequential(
            nn.Conv2d(dims[0], dims[0], 3, 1, 1),
            nn.GELU(),
        )

        if scale == 1:
            self.sr_head = nn.Conv2d(dims[0], out_ch, 3, 1, 1)
        elif upsample_mode == "pixelshuffle":
            layers = []
            cur = dims[0]
            for _ in range(int(math.log2(scale))):
                layers += [nn.Conv2d(cur, cur * 4, 3, 1, 1), nn.PixelShuffle(2), nn.GELU()]
            layers += [nn.Conv2d(cur, out_ch, 3, 1, 1)]
            self.sr_head = nn.Sequential(*layers)
        elif upsample_mode == "interp":
            self.sr_head = nn.Sequential(
                nn.Conv2d(dims[0], dims[0], 3, 1, 1),
                nn.GELU(),
                nn.Conv2d(dims[0], out_ch, 3, 1, 1),
            )
        else:
            raise ValueError("upsample_mode must be 'pixelshuffle' or 'interp'")

        self.out_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        cond = self.deg_encoder(x)
        x0 = self.stem(x)
        s1 = self.enc1(x0, cond)
        s2 = self.enc2(self.down1(s1), cond)
        s3 = self.enc3(self.down2(s2), cond)
        h = self.bottleneck(s3, cond)
        h = self.dec2(self.up2(h, s2), cond)
        h = self.dec1(self.up1(h, s1), cond)
        h = self.pre_out(h)

        if self.scale == 1:
            out = self.sr_head(h)
            base = x
        else:
            if self.upsample_mode == "interp":
                h = F.interpolate(h, scale_factor=self.scale, mode="bilinear", align_corners=False)
            out = self.sr_head(h)
            base = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)
        return base + out * self.out_scale


_PRESETS = {
    "tiny": dict(base_ch=64, ch_mults=(1, 2, 4), enc_depths=(2, 3, 4), bottleneck_depth=6, dec_depths=(3, 2), cond_dim=128, attn_heads=4, attn_window=8, attn_every=2),
    "small": dict(base_ch=96, ch_mults=(1, 2, 4), enc_depths=(3, 4, 6), bottleneck_depth=8, dec_depths=(4, 3), cond_dim=192, attn_heads=6, attn_window=8, attn_every=2),
    "large": dict(base_ch=128, ch_mults=(1, 2, 4), enc_depths=(4, 6, 8), bottleneck_depth=16, dec_depths=(6, 4), cond_dim=256, attn_heads=8, attn_window=8, attn_every=2),
    "xl": dict(base_ch=160, ch_mults=(1, 2, 4), enc_depths=(5, 7, 10), bottleneck_depth=24, dec_depths=(7, 5), cond_dim=320, attn_heads=10, attn_window=8, attn_every=2),
}


def make_generator(args):
    arch = getattr(args, "arch", "edsr")
    if arch == "edsr":
        return EDSRLite(
            scale=args.scale,
            n_feats=args.n_feats,
            n_resblocks=args.n_resblocks,
            k=getattr(args, "kernelsize", 3),
        )

    if arch != "blindsr_unet":
        raise ValueError(f"Unknown arch: {arch}")

    preset = getattr(args, "model_preset", "large")
    cfg = dict(_PRESETS.get(preset, _PRESETS["large"]))

    base_ch = int(getattr(args, "base_ch", 0) or cfg["base_ch"])
    bottleneck_depth = int(getattr(args, "bottleneck_depth", 0) or cfg["bottleneck_depth"])
    cond_dim = int(getattr(args, "cond_dim", 0) or cfg["cond_dim"])
    attn_heads = int(getattr(args, "attn_heads", 0) or cfg["attn_heads"])
    attn_window = int(getattr(args, "attn_window", 0) or cfg["attn_window"])
    attn_every = int(getattr(args, "attn_every", 0) or cfg["attn_every"])
    dropout = float(getattr(args, "dropout", 0.0) or 0.0)
    expansion = float(getattr(args, "expansion", 2.0) or 2.0)
    dw_kernel_size = int(getattr(args, "dw_kernel_size", 5) or 5)

    enc_depths = tuple(getattr(args, "enc_depths", None) or cfg["enc_depths"])
    dec_depths = tuple(getattr(args, "dec_depths", None) or cfg["dec_depths"])
    ch_mults = tuple(getattr(args, "ch_mults", None) or cfg["ch_mults"])

    return BlindSRUNet(
        scale=args.scale,
        in_ch=3,
        out_ch=3,
        base_ch=base_ch,
        ch_mults=ch_mults,
        enc_depths=enc_depths,
        bottleneck_depth=bottleneck_depth,
        dec_depths=dec_depths,
        cond_dim=cond_dim,
        expansion=expansion,
        dw_kernel_size=dw_kernel_size,
        attn_heads=attn_heads,
        attn_window=attn_window,
        attn_every=attn_every,
        dropout=dropout,
        upsample_mode=getattr(args, "upsample_mode", "pixelshuffle"),
    )