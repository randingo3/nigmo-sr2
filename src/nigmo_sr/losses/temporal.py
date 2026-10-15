"""Temporal consistency losses for video SR training.

``TemporalWarpConsistencyLoss`` owns a small *trainable* LR flow network. The
VSR trainer appends its parameters to the generator optimizer after G's own
parameters; keep that order or old resume checkpoints' optimizer state won't
line up.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F



class _LRFlow(nn.Module):
    def __init__(self, ch=3):
        super().__init__()
        nf = 32
        self.net = nn.Sequential(
            nn.Conv2d(ch*2, nf, 3,1,1), nn.ReLU(inplace=True),
            nn.Conv2d(nf, nf, 3,1,1), nn.ReLU(inplace=True),
            nn.Conv2d(nf, nf, 3,1,1), nn.ReLU(inplace=True),
            nn.Conv2d(nf, 2, 3,1,1)
        )
    def forward(self, a, b):
        return self.net(torch.cat([a, b], dim=1))


# Grid kept in float32 on purpose (see vsrnet/align.py) - not common.flow.flow_warp.
def _warp(img, flow):
    B,C,H,W = img.shape
    yy, xx = torch.meshgrid(torch.linspace(-1,1,H, device=img.device),
                            torch.linspace(-1,1,W, device=img.device), indexing='ij')
    base = torch.stack((xx, yy), dim=-1).unsqueeze(0).repeat(B,1,1,1)
    dx = flow[:,0:1] * (2.0 / max(W-1,1))
    dy = flow[:,1:2] * (2.0 / max(H-1,1))
    grid = torch.stack((base[...,0] + dx.squeeze(1), base[...,1] + dy.squeeze(1)), dim=-1)
    return torch.clamp(F.grid_sample(img, grid, mode='bilinear', align_corners=True, padding_mode='border'), 0, 1)

class TemporalWarpConsistencyLoss(nn.Module):
    def __init__(self, scale=2, hp_weight=1.0, eps=1e-3):
        super().__init__()
        self.scale = scale
        self.flow = _LRFlow(ch=3)
        self.hp_weight = hp_weight
        self.eps = eps

        # 3x3 Laplacian high-pass (applied per-channel via groups=3)
        k = torch.tensor([[0,-1,0],
                          [-1,4,-1],
                          [0,-1,0]], dtype=torch.float32).view(1,1,3,3)
        self.register_buffer("lap_k", k)

    def charbonnier(self, x):
        return torch.sqrt(x * x + (self.eps * self.eps))

    def laplacian_hp(self, x):
        k = self.lap_k.to(dtype=x.dtype).repeat(3, 1, 1, 1)
        return F.conv2d(x, k, padding=1, groups=3)

    def forward(self, sr_center, sr_prev=None, sr_next=None,
                lr_center=None, lr_prev=None, lr_next=None):
        loss = 0.0
        cnt = 0

        def pair_loss(warped, target):
            # robust pixel + robust high-pass (targets shimmer without forcing blur)
            spatial = self.charbonnier(warped - target).mean()
            hp = self.charbonnier(self.laplacian_hp(warped) - self.laplacian_hp(target)).mean()
            return spatial + self.hp_weight * hp

        # prev -> center
        if (sr_prev is not None) and (lr_prev is not None) and (lr_center is not None):
            f = self.flow(lr_prev, lr_center)  # LR->LR flow
            f_up = F.interpolate(f, scale_factor=self.scale, mode='bilinear', align_corners=False) * self.scale
            warped = _warp(sr_prev, f_up)
            loss = loss + pair_loss(warped, sr_center)
            cnt += 1

        # next -> center
        if (sr_next is not None) and (lr_next is not None) and (lr_center is not None):
            f = self.flow(lr_next, lr_center)  # LR->LR flow
            f_up = F.interpolate(f, scale_factor=self.scale, mode='bilinear', align_corners=False) * self.scale
            warped = _warp(sr_next, f_up)
            loss = loss + pair_loss(warped, sr_center)
            cnt += 1

        return loss / max(cnt, 1)


class GTTemporalHighFreqDeltaLoss(nn.Module):
    """Supervise frame-to-frame high-frequency *changes* against paired GT.

    This does not force neighboring SR frames to be identical. Instead it asks
    the temporal derivative of reconstructed high-frequency detail to match the
    temporal derivative that genuinely exists in the GT sequence. That targets
    shimmer while preserving real moving / changing detail.
    """
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = float(eps)
        k = torch.tensor([[0, -1, 0],
                          [-1, 4, -1],
                          [0, -1, 0]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("lap_k", k)

    def charbonnier(self, x):
        return torch.sqrt(x * x + self.eps * self.eps)

    def highpass(self, x):
        c = x.shape[1]
        k = self.lap_k.to(dtype=x.dtype).repeat(c, 1, 1, 1)
        return F.conv2d(x, k, padding=1, groups=c)

    def forward(self, sr_seq, gt_seq):
        if len(sr_seq) != len(gt_seq):
            raise ValueError(f"SR/GT sequence lengths differ: {len(sr_seq)} vs {len(gt_seq)}")
        if len(sr_seq) < 2:
            if sr_seq:
                return sr_seq[0].new_zeros(())
            return torch.tensor(0.0)

        loss = sr_seq[0].new_zeros(())
        for i in range(1, len(sr_seq)):
            d_sr = sr_seq[i] - sr_seq[i - 1]
            d_gt = gt_seq[i] - gt_seq[i - 1]
            err = self.highpass(d_sr) - self.highpass(d_gt)
            loss = loss + self.charbonnier(err).mean()
        return loss / float(len(sr_seq) - 1)
