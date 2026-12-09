"""LR->LR flow estimators used by PropVSRNet.

* ``LRFlow``: lightweight 4-conv estimator (pixel offsets by default; normalized
  when ``flow_units='normalized'`` for legacy checkpoints).
* ``PyramidLRFlow``: 3-level coarse-to-fine pixel-space estimator that tracks
  larger displacements (>4px) across arbitrary resolutions.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ....common.flow import flow_warp


class LRFlow(nn.Module):
    """Tiny LR->LR flow estimator (pixel offsets by default; normalized for legacy checkpoints)."""
    def __init__(self, ch=3, nf=32, max_norm=0.40, flow_units="pixels", max_disp=25.0):
        super().__init__()
        if flow_units not in ("pixels", "normalized"):
            raise ValueError(f"flow_units must be 'pixels' or 'normalized', got {flow_units!r}")
        self.flow_units = flow_units
        self.max_norm = float(max_norm)
        self.max_disp = float(max_disp)
        self.net = nn.Sequential(
            nn.Conv2d(ch * 2, nf, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(nf, nf, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(nf, nf, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(nf, 2, 3, 1, 1),
        )

    def forward(self, a, b):
        raw = self.net(torch.cat([a, b], dim=1))
        scale = self.max_disp if self.flow_units == "pixels" else self.max_norm
        return torch.tanh(raw) * scale


class _PyramidFlowBlock(nn.Module):
    def __init__(self, ch=3, nf=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch * 2 + 2, nf, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(nf, nf, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(nf, nf, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(nf, 2, 3, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, a_warped, b, init_flow):
        return self.net(torch.cat([a_warped, b, init_flow], dim=1))


class PyramidLRFlow(nn.Module):
    """3-level coarse-to-fine pixel-space optical flow estimator (tracks large motion)."""

    def __init__(self, ch=3, nf=32, num_levels=3, max_disp=40.0):
        super().__init__()
        if num_levels < 2:
            raise ValueError("num_levels must be >= 2")
        self.num_levels = int(num_levels)
        self.max_disp = float(max_disp)
        self.flow_units = "pixels"
        self.levels = nn.ModuleList([_PyramidFlowBlock(ch=ch, nf=nf) for _ in range(self.num_levels)])

    def forward(self, a, b):
        # Build fine-to-coarse pyramid [full, 1/2, 1/4, ...] then iterate coarse -> fine.
        pyr_a = [a]
        pyr_b = [b]
        for _ in range(self.num_levels - 1):
            h, w = pyr_a[-1].shape[-2:]
            nh, nw = max(1, (h + 1) // 2), max(1, (w + 1) // 2)
            pyr_a.append(F.interpolate(pyr_a[-1], size=(nh, nw), mode="bilinear", align_corners=False))
            pyr_b.append(F.interpolate(pyr_b[-1], size=(nh, nw), mode="bilinear", align_corners=False))

        pyr_a.reverse()
        pyr_b.reverse()

        flow = None
        for idx, (la, lb, block) in enumerate(zip(pyr_a, pyr_b, self.levels)):
            h, w = la.shape[-2:]
            if flow is None:
                flow = la.new_zeros(la.size(0), 2, h, w)
                a_warped = la
            else:
                ph, pw = flow.shape[-2:]
                up = F.interpolate(flow, size=(h, w), mode="bilinear", align_corners=False)
                sx = float(w) / float(max(pw, 1))
                sy = float(h) / float(max(ph, 1))
                flow = torch.stack((up[:, 0] * sx, up[:, 1] * sy), dim=1)
                a_warped = flow_warp(la, flow, padding_mode="border", align_corners=True)
            flow = flow + block(a_warped, lb, flow)

        return torch.tanh(flow / self.max_disp) * self.max_disp
