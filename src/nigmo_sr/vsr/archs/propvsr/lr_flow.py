"""Tiny LR->LR flow estimator used by PropVSRNet.

By default (``flow_units='pixels'``), outputs bounded pixel displacements
``[-max_disp, +max_disp]`` so the 9x9 receptive-field CNN generalizes across
resolutions and aspect ratios. ``flow_units='normalized'`` preserves the legacy
``[-max_norm, +max_norm]`` normalized-grid convention for pre-fix checkpoints.
"""
import torch
import torch.nn as nn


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
