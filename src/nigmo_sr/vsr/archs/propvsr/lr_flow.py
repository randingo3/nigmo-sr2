"""Tiny LR->LR flow estimator (normalized grid offsets) used by PropVSRNet."""
import torch
import torch.nn as nn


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
