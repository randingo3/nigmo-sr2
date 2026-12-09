"""Temporal consistency losses for video SR training.

``TemporalWarpConsistencyLoss`` owns a small *trainable* LR flow network (or
accepts an external flow estimator such as frozen SPyNet). The VSR trainer
appends its parameters to the generator optimizer after G's own parameters;
keep that order or old resume checkpoints' optimizer state won't line up.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _LRFlow(nn.Module):
    def __init__(self, ch=3):
        super().__init__()
        nf = 32
        self.net = nn.Sequential(
            nn.Conv2d(ch * 2, nf, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(nf, nf, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(nf, nf, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(nf, 2, 3, 1, 1)
        )

    def forward(self, a, b):
        return self.net(torch.cat([a, b], dim=1))


# Grid and grid_sample kept in float32 for sub-pixel accuracy under AMP.
def _warp(img, flow):
    B, _, H, W = img.shape
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, H, device=img.device, dtype=torch.float32),
        torch.linspace(-1, 1, W, device=img.device, dtype=torch.float32),
        indexing='ij',
    )
    base = torch.stack((xx, yy), dim=-1).unsqueeze(0).expand(B, -1, -1, -1)
    flow_f = flow.float()
    dx = flow_f[:, 0] * (2.0 / max(W - 1, 1))
    dy = flow_f[:, 1] * (2.0 / max(H - 1, 1))
    grid = torch.stack((base[..., 0] + dx, base[..., 1] + dy), dim=-1)
    if img.dtype != torch.float32:
        out = F.grid_sample(img.float(), grid, mode='bilinear', align_corners=True, padding_mode='border')
        return torch.clamp(out, 0, 1).to(dtype=img.dtype)
    return torch.clamp(F.grid_sample(img, grid, mode='bilinear', align_corners=True, padding_mode='border'), 0, 1)


class TemporalWarpConsistencyLoss(nn.Module):
    """Occlusion-aware SR warp consistency with LR photometric flow supervision.

    ``photo_weight > 0`` supervises the internal LR flow directly against the
    fixed LR frames so it cannot cheat by warping unrelated matching patches.
    ``occ_alpha > 0`` soft-masks disoccluded / scene-cut pixels using the
    detached LR warp error before penalizing SR consistency.
    """

    def __init__(self, scale=2, hp_weight=1.0, eps=1e-3, photo_weight=0.25, occ_alpha=10.0, flow_net=None):
        super().__init__()
        self.scale = scale
        self.flow = flow_net if flow_net is not None else _LRFlow(ch=3)
        self.hp_weight = float(hp_weight)
        self.eps = float(eps)
        self.photo_weight = float(photo_weight)
        self.occ_alpha = float(occ_alpha)

        # 3x3 Laplacian high-pass (applied per-channel via groups=3)
        k = torch.tensor([[0, -1, 0],
                          [-1, 4, -1],
                          [0, -1, 0]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("lap_k", k)

    def charbonnier(self, x):
        return torch.sqrt(x * x + (self.eps * self.eps))

    def laplacian_hp(self, x):
        k = self.lap_k.to(dtype=x.dtype).repeat(3, 1, 1, 1)
        return F.conv2d(x, k, padding=1, groups=3)

    def _pair_term(self, sr_nbr, sr_center, lr_nbr, lr_center):
        f = self.flow(lr_nbr, lr_center)  # LR->LR flow in pixels
        lr_warped = _warp(lr_nbr, f)

        # Anchor internal flow on fixed LR frames so it cannot cheat via SR loss.
        photo = self.charbonnier(lr_warped - lr_center).mean() if self.photo_weight > 0 else 0.0

        # Detached soft occlusion / confidence mask from LR photometric error.
        if self.occ_alpha > 0:
            lr_err = (lr_warped - lr_center).abs().mean(dim=1, keepdim=True)
            occ_lr = torch.exp(-self.occ_alpha * lr_err).detach()
            occ_hr = F.interpolate(occ_lr, size=sr_center.shape[-2:], mode='bilinear', align_corners=False)
        else:
            occ_hr = 1.0

        if self.scale == 1:
            f_up = f
        else:
            f_up = F.interpolate(f, scale_factor=self.scale, mode='bilinear', align_corners=False) * self.scale
        warped = _warp(sr_nbr, f_up)

        # Robust pixel + robust high-pass (targets shimmer without forcing blur)
        spatial = (occ_hr * self.charbonnier(warped - sr_center)).mean()
        hp = (occ_hr * self.charbonnier(self.laplacian_hp(warped) - self.laplacian_hp(sr_center))).mean()
        return spatial + self.hp_weight * hp + self.photo_weight * photo

    def forward(self, sr_center, sr_prev=None, sr_next=None,
                lr_center=None, lr_prev=None, lr_next=None):
        loss = 0.0
        cnt = 0

        if (sr_prev is not None) and (lr_prev is not None) and (lr_center is not None):
            loss = loss + self._pair_term(sr_prev, sr_center, lr_prev, lr_center)
            cnt += 1

        if (sr_next is not None) and (lr_next is not None) and (lr_center is not None):
            loss = loss + self._pair_term(sr_next, sr_center, lr_next, lr_center)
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
