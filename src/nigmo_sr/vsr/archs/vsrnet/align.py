"""Offset-based feature alignment for the sliding-window VSRNet.

The convolutional offset predictor operates in *pixel* displacement units
regardless of input resolution, and ``flow_warp`` constructs the sampling grid
in float32 for sub-pixel accuracy under fp16/bf16 inference and AMP training.
"""
import torch
import torch.nn as nn

from ....common.flow import flow_warp


class OffsetAlign(nn.Module):
    def __init__(self, n_feats=64, lr_train_crop=64):
        super().__init__()
        # Retained for CLI/checkpoint config compatibility; pixel-space conv
        # displacements are resolution-invariant and do not require crop scaling.
        self.lr_train_crop = lr_train_crop
        self.net = nn.Sequential(
            nn.Conv2d(2*n_feats, n_feats, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, n_feats, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, 2, 3, 1, 1)
        )

    def forward(self, nbr_feat, ref_feat):
        flow = self.net(torch.cat([nbr_feat, ref_feat], dim=1))
        warped = flow_warp(nbr_feat, flow, padding_mode="border", align_corners=True)
        return warped, flow
