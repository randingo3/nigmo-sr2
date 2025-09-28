# vsr_model.py (augmented with VSRNet)
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

def default_conv(in_ch, out_ch, k=3, bias=True):
    p = k // 2
    return nn.Conv2d(in_ch, out_ch, k, padding=p, bias=bias)

class ResBlock(nn.Module):
    def __init__(self, n_feats, conv=default_conv, res_scale=0.1):
        super().__init__()
        self.res_scale = res_scale
        self.body = nn.Sequential(
            conv(n_feats, n_feats, 3), nn.ReLU(inplace=True),
            conv(n_feats, n_feats, 3),
        )
    def forward(self, x):
        res = self.body(x) * self.res_scale
        return x + res

class Upsampler(nn.Sequential):
    def __init__(self, scale, n_feats, conv=default_conv):
        m = []
        if scale in (2, 4, 8):
            import math
            n_up = int(math.log2(scale))
            for _ in range(n_up):
                m.extend([conv(n_feats, 4*n_feats, 3), nn.PixelShuffle(2), nn.ReLU(inplace=True)])
        elif scale == 3:
            m.extend([conv(n_feats, 9*n_feats, 3), nn.PixelShuffle(3), nn.ReLU(inplace=True)])
        super().__init__(*m)

class EDSRLite(nn.Module):
    def __init__(self, scale=2, in_ch=3, out_ch=3, n_feats=64, n_resblocks=40):
        super().__init__()
        self.scale = scale
        self.head = default_conv(in_ch, n_feats, 3)
        self.body = nn.Sequential(*[ResBlock(n_feats) for _ in range(n_resblocks)])
        self.tail = nn.Sequential(Upsampler(scale, n_feats), default_conv(n_feats, out_ch, 3))
    def forward(self, x):
        x = self.head(x)
        res = self.body(x) + x
        out = self.tail(res)
        return out

class OffsetAlign(nn.Module):
    def __init__(self, n_feats=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2*n_feats, n_feats, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, n_feats, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, 2, 3, 1, 1)
        )
    def forward(self, nbr_feat, ref_feat):
        B, C, H, W = nbr_feat.shape
        flow = self.net(torch.cat([nbr_feat, ref_feat], dim=1))
        y_lin = torch.linspace(-1, 1, H, device=nbr_feat.device)
        x_lin = torch.linspace(-1, 1, W, device=nbr_feat.device)
        grid_y, grid_x = torch.meshgrid(y_lin, x_lin, indexing='ij')
        base_grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0).repeat(B,1,1,1)
        dx = flow[:,0:1] * (2.0 / max(W-1,1))
        dy = flow[:,1:2] * (2.0 / max(H-1,1))
        vgrid = torch.stack((base_grid[...,0] + dx.squeeze(1), base_grid[...,1] + dy.squeeze(1)), dim=-1)
        warped = F.grid_sample(nbr_feat, vgrid, mode='bilinear', align_corners=True, padding_mode='border')
        return warped, flow

class TemporalAttention(nn.Module):
    def __init__(self, n_feats=64):
        super().__init__()
        self.sim = nn.Sequential(
            nn.Conv2d(2*n_feats, n_feats, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, 1, 3, 1, 1)
        )
    def forward(self, aligned_feats: List[torch.Tensor], ref_feat: torch.Tensor):
        weights = []
        for f in aligned_feats:
            w = torch.sigmoid(self.sim(torch.cat([f, ref_feat], dim=1)))
            weights.append(w)
        Wsum = torch.clamp(sum(weights), min=1e-6)
        fused = sum(w*f for w,f in zip(weights, aligned_feats)) / Wsum
        return fused, weights

class VSRNet(nn.Module):
    def __init__(self, scale=2, n_feats=64, n_resblocks=40, align_feats=64, temporal_mode='offset_attn', T=5):
        super().__init__()
        assert T % 2 == 1
        self.scale = scale; self.T = T; self.temporal_mode = temporal_mode
        self.feat = nn.Sequential(default_conv(3, n_feats, 3), *[ResBlock(n_feats) for _ in range(8)])
        if temporal_mode == 'offset_attn':
            self.align = OffsetAlign(n_feats=n_feats)
            self.fuse = TemporalAttention(n_feats=n_feats)
        else:
            self.align = None; self.fuse = None
        self.trunk = nn.Sequential(*[ResBlock(n_feats) for _ in range(n_resblocks)])
        self.ups = Upsampler(scale, n_feats)
        self.tail = default_conv(n_feats, 3, 3)

    def forward(self, lr_stack: list, return_aux: bool=False):
        K = len(lr_stack); assert K % 2 == 1
        c = K // 2
        feats = [self.feat(x) for x in lr_stack]
        ref = feats[c]
        aux = {}
        if self.temporal_mode == 'offset_attn':
            aligned, flows = [], []
            for i, f in enumerate(feats):
                if i == c:
                    aligned.append(f); flows.append(torch.zeros(f.size(0),2,f.size(2),f.size(3), device=f.device))
                else:
                    w, fl = self.align(f, ref)
                    aligned.append(w); flows.append(fl)
            fused, weights = self.fuse(aligned, ref)
            aux['flows'] = flows; aux['weights'] = weights
        else:
            x = torch.cat(feats, dim=1)
            reduce = nn.Conv2d(x.size(1), feats[0].size(1), 1).to(x.device)
            fused = reduce(x)
        h = self.trunk(fused) + fused
        out = self.tail(self.ups(h))
        return (out, aux) if return_aux else out

    @torch.no_grad()
    def infer_sequence(self, lr_seq: List[torch.Tensor], T=5):
        K = len(lr_seq); r = T // 2
        def mirror(i):
            if i < 0: return -i
            if i >= K: return 2*K - i - 2
            return i
        outputs = []
        for t in range(K):
            window = [lr_seq[mirror(t+dt)] for dt in range(-r, r+1)]
            out = self.forward(window)
            outputs.append(out.clamp(0,1))
        return outputs