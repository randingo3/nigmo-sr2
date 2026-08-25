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
    def __init__(self, n_feats=64, lr_train_crop=64):
        super().__init__()
        self.lr_train_crop = lr_train_crop
        self.net = nn.Sequential(
            nn.Conv2d(2*n_feats, n_feats, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, n_feats, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, 2, 3, 1, 1)
        )
    def forward(self, nbr_feat, ref_feat):
        B, C, H, W = nbr_feat.shape
        flow = self.net(torch.cat([nbr_feat, ref_feat], dim=1))
        # compensate for being trained at fixed crop size
        lr_train = self.lr_train_crop  # your LR crop size during training
        sx = (W - 1) / max(lr_train - 1, 1)
        sy = (H - 1) / max(lr_train - 1, 1)
        flow = flow.clone()
        flow[:, 0:1] = flow[:, 0:1] * sx
        flow[:, 1:2] = flow[:, 1:2] * sy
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
    def __init__(self, scale=2, n_feats=64, n_resblocks=40, align_feats=64, temporal_mode='offset_attn', T=5, lr_train_crop=64):
        super().__init__()
        assert T % 2 == 1
        self.scale = scale; self.T = T; self.temporal_mode = temporal_mode
        self.feat = nn.Sequential(default_conv(3, n_feats, 3), *[ResBlock(n_feats) for _ in range(8)])
        if temporal_mode == 'offset_attn':
            self.align = OffsetAlign(n_feats=n_feats, lr_train_crop=lr_train_crop)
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
    

# --- Propagation VSR (center-output, BasicVSR-style feature propagation) ---

class LRFlow(nn.Module):
    """Tiny LR->LR flow estimator that outputs NORMALIZED grid offsets (dx,dy in [-max_norm, +max_norm])."""
    def __init__(self, ch=3, nf=32, max_norm=0.40):
        super().__init__()
        self.max_norm = max_norm
        self.net = nn.Sequential(
            nn.Conv2d(ch * 2, nf, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(nf, nf, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(nf, nf, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(nf, 2, 3, 1, 1),
        )

    def forward(self, a, b):
        raw = self.net(torch.cat([a, b], dim=1))
        # normalized grid offsets (NOT pixels)
        return torch.tanh(raw) * self.max_norm


def make_base_grid(x):
    """Create a [1,H,W,2] normalized sampling grid matching ``x``.

    The batch dimension is intentionally 1 so it broadcasts across the batch.
    Callers that perform repeated warps at one resolution can cache this tensor.
    """
    _, _, H, W = x.shape
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, H, device=x.device, dtype=x.dtype),
        torch.linspace(-1, 1, W, device=x.device, dtype=x.dtype),
        indexing='ij'
    )
    return torch.stack((xx, yy), dim=-1).unsqueeze(0)  # [1,H,W,2]


def warp_with_flow(x, flow, base_grid=None):
    """
    x:         [B,C,H,W]
    flow:      [B,2,H,W] in NORMALIZED grid units (dx, dy)
    base_grid: optional cached [1,H,W,2] (or [B,H,W,2]) normalized grid

    Supplying ``base_grid`` avoids rebuilding linspace/meshgrid/stack for every
    warp.  Omitting it preserves the original standalone behavior.
    """
    if base_grid is None:
        base_grid = make_base_grid(x)

    # [B,2,H,W] -> [B,H,W,2]; base_grid broadcasts over batch.
    grid = base_grid + flow.permute(0, 2, 3, 1)
    return F.grid_sample(x, grid, mode='bilinear', align_corners=True, padding_mode='border')



class PropVSRNet(nn.Module):
    """
    Bidirectional feature propagation over the LR window, output center frame SR.
    Designed so old checkpoints can load feat/trunk/ups/tail.
    """
    def __init__(self, scale=2, n_feats=64, n_resblocks=40, T=5, prop_blocks=2):
        super().__init__()
        assert T % 2 == 1
        self.scale = scale
        self.T = T

        # keep these names to allow partial checkpoint reuse
        self.feat = nn.Sequential(default_conv(3, n_feats, 3), *[ResBlock(n_feats) for _ in range(8)])
        self.trunk = nn.Sequential(*[ResBlock(n_feats) for _ in range(n_resblocks)])
        self.ups = Upsampler(scale, n_feats)
        self.tail = default_conv(n_feats, 3, 3)

        # propagation-specific bits
        self.flow = LRFlow(ch=3)

        def make_fuser(in_ch):
            layers = [default_conv(in_ch, n_feats, 3), nn.ReLU(inplace=True)]
            for _ in range(prop_blocks):
                layers.append(ResBlock(n_feats))
            return nn.Sequential(*layers)

        self.fuse_fwd = make_fuser(n_feats * 2)   # [feat_t, warped_h]
        self.fuse_bwd = make_fuser(n_feats * 2)
        self.fuse_center = make_fuser(n_feats * 3)  # [feat_c, h_fwd_c, h_bwd_c]

    def forward(self, lr_stack: list, return_aux: bool = False):
        K = len(lr_stack)
        assert K % 2 == 1
        c = K // 2

        feats = [self.feat(x) for x in lr_stack]

        aux = {}
        # Reuse one sampling grid for every warp in this fixed-size window.
        base_grid = make_base_grid(feats[0])

        # forward propagation
        h = torch.zeros_like(feats[0])
        h_fwd = []
        fwd_flows = [None] * K
        for t in range(K):
            if t > 0:
                f = self.flow(lr_stack[t - 1], lr_stack[t])
                fwd_flows[t] = f
                h = warp_with_flow(h, f, base_grid)
            h = self.fuse_fwd(torch.cat([feats[t], h], dim=1))
            h_fwd.append(h)

        # backward propagation
        h = torch.zeros_like(feats[0])
        h_bwd = [None] * K
        bwd_flows = [None] * K
        for t in range(K - 1, -1, -1):
            if t < K - 1:
                f = self.flow(lr_stack[t + 1], lr_stack[t])
                bwd_flows[t] = f
                h = warp_with_flow(h, f, base_grid)
            h = self.fuse_bwd(torch.cat([feats[t], h], dim=1))
            h_bwd[t] = h

        fused = self.fuse_center(torch.cat([feats[c], h_fwd[c], h_bwd[c]], dim=1))

        out_feat = self.trunk(fused) + fused
        out = self.tail(self.ups(out_feat))

        if return_aux:
            aux["fwd_flows"] = fwd_flows
            aux["bwd_flows"] = bwd_flows
            return out, aux
        return out

    @torch.no_grad()
    def infer_sequence(self, lr_seq: List[torch.Tensor], T=5):
        # same sliding-window inference pattern as VSRNet
        K = len(lr_seq); r = T // 2
        def mirror(i):
            if i < 0: return -i
            if i >= K: return 2*K - i - 2
            return i
        outputs = []
        for t in range(K):
            window = [lr_seq[mirror(t+dt)] for dt in range(-r, r+1)]
            out = self.forward(window)
            outputs.append(out.clamp(0, 1))
        return outputs
