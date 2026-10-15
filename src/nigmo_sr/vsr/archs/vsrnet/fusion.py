"""Per-pixel temporal attention fusion of aligned neighbour features."""
from typing import List

import torch
import torch.nn as nn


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
