"""Degradation-conditioned UNet for blind SISR."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import AttnBottleneck
from .degradation_encoder import DegradationEncoder
from .layers import CondStage, Downsample, UpsampleFuse, icnr_init_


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
        use_rpb=False,
        use_shifted_window=False,
        icnr_init=False,
    ):
        super().__init__()
        if scale not in (1, 2, 4):
            raise ValueError("scale must be 1, 2, or 4")
        if len(ch_mults) != 3 or len(enc_depths) != 3 or len(dec_depths) != 2:
            raise ValueError("Expected ch_mults len=3, enc_depths len=3, dec_depths len=2")
        self.scale = scale
        self.upsample_mode = upsample_mode
        self.use_rpb = bool(use_rpb)
        self.use_shifted_window = bool(use_shifted_window)
        self._arch = dict(
            name="blindsr_unet", scale=scale, in_ch=in_ch, out_ch=out_ch, base_ch=base_ch,
            ch_mults=list(ch_mults), enc_depths=list(enc_depths), bottleneck_depth=bottleneck_depth,
            dec_depths=list(dec_depths), cond_dim=cond_dim, expansion=expansion,
            dw_kernel_size=dw_kernel_size, attn_heads=attn_heads, attn_window=attn_window,
            attn_every=attn_every, dropout=dropout, upsample_mode=upsample_mode,
            use_rpb=self.use_rpb, use_shifted_window=self.use_shifted_window,
        )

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
            expansion=expansion, dw_kernel_size=dw_kernel_size,
            dropout=dropout, attn_every=attn_every,
            use_shifted_window=self.use_shifted_window,
            use_rpb=self.use_rpb,
        )

        self.up2 = UpsampleFuse(dims[2], dims[1], dims[1], icnr=icnr_init)
        self.dec2 = CondStage(dims[1], dec_depths[0], cond_dim, expansion, dw_kernel_size, dropout)
        self.up1 = UpsampleFuse(dims[1], dims[0], dims[0], icnr=icnr_init)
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
                ps_conv = nn.Conv2d(cur, cur * 4, 3, 1, 1)
                if icnr_init:
                    icnr_init_(ps_conv, scale=2)
                layers += [ps_conv, nn.PixelShuffle(2), nn.GELU()]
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

    def arch_config(self):
        return dict(self._arch)

    def forward(self, x, cond=None):
        if cond is None:
            cond = self.deg_encoder(x)
        elif cond.size(0) == 1 and x.size(0) > 1:
            cond = cond.expand(x.size(0), -1)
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
