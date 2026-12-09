"""Offset-based feature alignment for the sliding-window VSRNet.

* ``OffsetAlign``: lightweight 3-conv pixel-space offset aligner.
* ``PyramidOffsetAlign``: 3-level coarse-to-fine feature aligner that tracks
  larger displacements (>3px) across arbitrary resolutions.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ....common.flow import flow_warp


class OffsetAlign(nn.Module):
    def __init__(self, n_feats=64, lr_train_crop=64):
        super().__init__()
        # Retained for CLI/checkpoint config compatibility; pixel-space conv
        # displacements are resolution-invariant and do not require crop scaling.
        self.lr_train_crop = lr_train_crop
        self.net = nn.Sequential(
            nn.Conv2d(2 * n_feats, n_feats, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, n_feats, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, 2, 3, 1, 1),
        )

    def forward(self, nbr_feat, ref_feat):
        flow = self.net(torch.cat([nbr_feat, ref_feat], dim=1))
        warped = flow_warp(nbr_feat, flow, padding_mode="border", align_corners=True)
        return warped, flow


class _PyramidAlignBlock(nn.Module):
    def __init__(self, n_feats=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2 * n_feats + 2, n_feats, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(n_feats, n_feats, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(n_feats, 2, 3, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, nbr_warped, ref_feat, init_flow):
        return self.net(torch.cat([nbr_warped, ref_feat, init_flow], dim=1))


class PyramidOffsetAlign(nn.Module):
    """3-level coarse-to-fine pixel-space feature aligner for VSRNet."""

    def __init__(self, n_feats=64, lr_train_crop=64, num_levels=3, max_disp=40.0):
        super().__init__()
        self.lr_train_crop = lr_train_crop
        self.num_levels = int(num_levels)
        self.max_disp = float(max_disp)
        self.levels = nn.ModuleList([_PyramidAlignBlock(n_feats=n_feats) for _ in range(self.num_levels)])

    def forward(self, nbr_feat, ref_feat):
        pyr_nbr = [nbr_feat]
        pyr_ref = [ref_feat]
        for _ in range(self.num_levels - 1):
            h, w = pyr_nbr[-1].shape[-2:]
            nh, nw = max(1, (h + 1) // 2), max(1, (w + 1) // 2)
            pyr_nbr.append(F.interpolate(pyr_nbr[-1], size=(nh, nw), mode="bilinear", align_corners=False))
            pyr_ref.append(F.interpolate(pyr_ref[-1], size=(nh, nw), mode="bilinear", align_corners=False))

        pyr_nbr.reverse()
        pyr_ref.reverse()

        flow = None
        for ln, lr, block in zip(pyr_nbr, pyr_ref, self.levels):
            h, w = ln.shape[-2:]
            if flow is None:
                flow = ln.new_zeros(ln.size(0), 2, h, w)
                nbr_w = ln
            else:
                ph, pw = flow.shape[-2:]
                up = F.interpolate(flow, size=(h, w), mode="bilinear", align_corners=False)
                sx = float(w) / float(max(pw, 1))
                sy = float(h) / float(max(ph, 1))
                flow = torch.stack((up[:, 0] * sx, up[:, 1] * sy), dim=1)
                nbr_w = flow_warp(ln, flow, padding_mode="border", align_corners=True)
            flow = flow + block(nbr_w, lr, flow)

        flow = torch.tanh(flow / self.max_disp) * self.max_disp
        warped = flow_warp(nbr_feat, flow, padding_mode="border", align_corners=True)
        return warped, flow
