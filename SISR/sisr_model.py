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
            # identity path (no upsampling)
            m.append(nn.Identity())
        elif scale in (2, 4):
            for _ in range(int(scale).bit_length() - 1):  # 2x twice if 4x
                m += [conv(n_feats, 4 * n_feats, 3), nn.PixelShuffle(2)]
        else:
            raise ValueError("Scale must be 1, 2, or 4")
        super().__init__(*m)

class EDSRLite(nn.Module):
    """
    Simple, fast baseline. scale in {1,2,4}. ~8-16 resblocks recommended.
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
        # x is LR when scale>1; HR when scale==1
        x = self.head(x)
        res = self.body(x) + x
        out = self.tail(res)
        return out
