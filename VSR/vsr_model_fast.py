# vsr_model.py (fast path w/ feature cache + grid cache)
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict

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
        return x + self.body(x) * self.res_scale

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
    """
    Offset-based alignment with cached base grid (per HxW, device, dtype).
    Avoids rebuilding linspace/meshgrid every call.
    """
    def __init__(self, n_feats=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2*n_feats, n_feats, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, n_feats, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, 2, 3, 1, 1)
        )
        self._grid_cache: Dict[Tuple[int,int,int,torch.dtype], torch.Tensor] = {}

    def _get_base_grid(self, B: int, H: int, W: int, device, dtype):
        key = ((device.index if isinstance(device, torch.device) and device.type == "cuda" else -1), H, W, dtype)
        g = self._grid_cache.get(key, None)
        if g is None:
            y = torch.linspace(-1, 1, steps=H, device=device, dtype=dtype)
            x = torch.linspace(-1, 1, steps=W, device=device, dtype=dtype)
            grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
            g = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)  # [1,H,W,2]
            self._grid_cache[key] = g
        if g.size(0) != B:
            g = g.expand(B, -1, -1, -1)
        return g

    def forward(self, nbr_feat, ref_feat):
        B, C, H, W = nbr_feat.shape
        flow = self.net(torch.cat([nbr_feat, ref_feat], dim=1))  # [B,2,H,W] in same dtype
        # Convert pixel-like offsets to normalized grid offsets
        # NOTE: keep math in the current dtype for speed; constants cast automatically.
        scale_x = 2.0 / max(W - 1, 1)
        scale_y = 2.0 / max(H - 1, 1)
        dx = flow[:, 0:1] * scale_x
        dy = flow[:, 1:2] * scale_y

        base = self._get_base_grid(B, H, W, nbr_feat.device, nbr_feat.dtype)  # [B,H,W,2]
        vgrid = torch.stack((base[..., 0] + dx.squeeze(1), base[..., 1] + dy.squeeze(1)), dim=-1)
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
        fused = sum(w * f for w, f in zip(weights, aligned_feats)) / Wsum
        return fused, weights

class VSRNet(nn.Module):
    """
    - Adds feature extraction accessor for caching across a sliding window.
    - Adds forward_from_feats to reuse precomputed feats.
    - Builds 'reduce' once when temporal_mode='stack_only' to avoid per-call module creation.
    """
    def __init__(self, scale=2, n_feats=64, n_resblocks=40, align_feats=64, temporal_mode='offset_attn', T=5):
        super().__init__()
        assert T % 2 == 1
        self.scale = scale
        self.T = T
        self.temporal_mode = temporal_mode

        self.feat = nn.Sequential(default_conv(3, n_feats, 3), *[ResBlock(n_feats) for _ in range(8)])
        if temporal_mode == 'offset_attn':
            self.align = OffsetAlign(n_feats=n_feats)
            self.fuse = TemporalAttention(n_feats=n_feats)
            self.reduce = None
        else:
            self.align = None
            self.fuse = None
            # single 1x1 conv to reduce concatenated feats back to n_feats
            self.reduce = nn.Conv2d(n_feats * T, n_feats, 1)

        self.trunk = nn.Sequential(*[ResBlock(n_feats) for _ in range(n_resblocks)])
        self.ups = Upsampler(scale, n_feats)
        self.tail = default_conv(n_feats, 3, 3)

    # ---- feature-level API (for caching) ----
    def extract_feat(self, x: torch.Tensor) -> torch.Tensor:
        return self.feat(x)

    def forward_from_feats(self, feats: List[torch.Tensor], return_aux: bool = False):
        K = len(feats)
        assert K % 2 == 1, "Window length must be odd"
        c = K // 2
        ref = feats[c]
        aux = {}

        if self.temporal_mode == 'offset_attn':
            aligned, flows = [], []
            for i, f in enumerate(feats):
                if i == c:
                    aligned.append(f)
                    flows.append(torch.zeros(f.size(0), 2, f.size(2), f.size(3), device=f.device, dtype=f.dtype))
                else:
                    w, fl = self.align(f, ref)
                    aligned.append(w)
                    flows.append(fl)
            fused, weights = self.fuse(aligned, ref)
            aux['flows'] = flows
            aux['weights'] = weights
        else:
            x = torch.cat(feats, dim=1)  # [B, K*C, H, W]
            fused = self.reduce(x)

        h = self.trunk(fused) + fused
        out = self.tail(self.ups(h))
        return (out, aux) if return_aux else out

    def forward(self, lr_stack: list, return_aux: bool = False):
        feats = [self.extract_feat(x) for x in lr_stack]
        return self.forward_from_feats(feats, return_aux=return_aux)

    @torch.no_grad()
    def infer_sequence(self, lr_seq: List[torch.Tensor], T=5):
        """
        Faster streaming inference with feature caching.
        lr_seq: list of tensors [1,3,H,W] on device of the model.
        """
        K = len(lr_seq)
        r = T // 2

        def mirror(i):
            if i < 0: return -i
            if i >= K: return 2*K - i - 2
            return i

        # precompute first window feats
        feats = [self.extract_feat(lr_seq[mirror(i)]) for i in range(0, T)]
        outputs = []
        for t in range(K):
            out = self.forward_from_feats(feats)
            outputs.append(out.clamp(0, 1))
            if t < K - 1:
                # slide: drop left, append next
                feats = feats[1:] + [self.extract_feat(lr_seq[mirror(t + r + 1)])]
        return outputs
