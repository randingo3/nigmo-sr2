"""Causal post-trunk temporal refiner (``--causal_post``)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ....common.blocks import ResBlock, default_conv


class CausalPostTrunkRefiner(nn.Module):
    """Lightweight recurrent refinement of reconstructed features.

    The module compares the current post-trunk/post-upsampler feature with the
    previous *refined* feature after motion warping.  It predicts a gated
    residual correction rather than a replacement feature.

    The correction head is zero-initialized, so enabling this module on an old
    checkpoint starts as an exact identity mapping until training learns a
    temporal correction.
    """
    def __init__(self, n_feats=64, n_blocks=3):
        super().__init__()
        if n_blocks < 0:
            raise ValueError("n_blocks must be >= 0")
        self.in_conv = default_conv(n_feats * 3, n_feats, 3)
        self.body = nn.Sequential(*[ResBlock(n_feats) for _ in range(n_blocks)])
        self.correction = default_conv(n_feats, n_feats, 3)
        self.gate = default_conv(n_feats, 1, 3)

        # Old/non-causal checkpoints remain visually identical at initialization.
        nn.init.zeros_(self.correction.weight)
        if self.correction.bias is not None:
            nn.init.zeros_(self.correction.bias)
        nn.init.zeros_(self.gate.weight)
        if self.gate.bias is not None:
            nn.init.zeros_(self.gate.bias)

    def forward(self, current_feat, prev_warped):
        delta = current_feat - prev_warped
        h = F.relu(self.in_conv(torch.cat([current_feat, prev_warped, delta], dim=1)), inplace=True)
        h = self.body(h)
        correction = self.correction(h)
        gate = torch.sigmoid(self.gate(h))
        refined = current_feat + gate * correction
        return refined, gate
