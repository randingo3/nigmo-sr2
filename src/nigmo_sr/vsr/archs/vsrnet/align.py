"""Offset-based feature alignment for the sliding-window VSRNet.

The sampling grid is built in float32 on purpose (not via common.flow.flow_warp,
which uses the input dtype): under fp16 autocast that keeps sub-pixel accuracy
at video resolutions.
"""
import torch
import torch.nn as nn

import torch.nn.functional as F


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
