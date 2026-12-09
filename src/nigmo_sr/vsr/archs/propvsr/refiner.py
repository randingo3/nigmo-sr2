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

    With ``occlusion_aware=True``, an extra 1-channel warp-confidence map
    (derived from warped LR RGB error + optional hard scene-cut reset) is
    concatenated to ``in_conv`` and multiplicatively modulates the output gate
    so disocclusions and hard cuts never ghost from the previous frame.

    The correction head is zero-initialized, so enabling this module on an old
    checkpoint starts as an exact identity mapping until training learns a
    temporal correction.
    """
    def __init__(self, n_feats=64, n_blocks=3, occlusion_aware=False):
        super().__init__()
        if n_blocks < 0:
            raise ValueError("n_blocks must be >= 0")
        self.occlusion_aware = bool(occlusion_aware)
        in_ch = n_feats * 3 + (1 if self.occlusion_aware else 0)
        self.in_conv = default_conv(in_ch, n_feats, 3)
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

    def forward(self, current_feat, prev_warped, confidence=None):
        delta = current_feat - prev_warped
        parts = [current_feat, prev_warped, delta]
        if self.occlusion_aware:
            if confidence is None:
                confidence = current_feat.new_ones(
                    current_feat.size(0), 1, current_feat.size(2), current_feat.size(3)
                )
            parts.append(confidence.to(dtype=current_feat.dtype))
        h = F.relu(self.in_conv(torch.cat(parts, dim=1)), inplace=True)
        h = self.body(h)
        correction = self.correction(h)
        gate = torch.sigmoid(self.gate(h))
        if confidence is not None:
            gate = gate * confidence.to(dtype=gate.dtype)
        refined = current_feat + gate * correction
        return refined, gate
