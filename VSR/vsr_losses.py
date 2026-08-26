# vsr_losses.py (augmented)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg19, VGG19_Weights

class PixelLoss(nn.Module):
    def __init__(self, mode='l1'):
        super().__init__()
        assert mode in {'l1','l2'}
        self.mode = mode
    def forward(self, pred, target):
        return F.l1_loss(pred, target) if self.mode=='l1' else F.mse_loss(pred, target)

class GradientLoss(nn.Module):
    def forward(self, pred, target):
        sobel_x = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=pred.dtype, device=pred.device).view(1,1,3,3)/4.0
        sobel_y = sobel_x.transpose(2,3)
        def grad(img):
            gx = F.conv2d(img, sobel_x.repeat(3,1,1,1), padding=1, groups=3)
            gy = F.conv2d(img, sobel_y.repeat(3,1,1,1), padding=1, groups=3)
            return torch.sqrt(gx*gx + gy*gy + 1e-6)
        return F.l1_loss(grad(pred), grad(target))

class FrequencyLoss(nn.Module):
    def __init__(self, cutoff=0.2, mode='l1'):
        super().__init__()
        self.cutoff = cutoff
        self.mode = mode
    def forward(self, pred, target):
        B,C,H,W = pred.shape
        fx = torch.fft.fft2(pred, norm='ortho')
        fy = torch.fft.fft2(target, norm='ortho')
        yy, xx = torch.meshgrid(torch.linspace(-1,1,H, device=pred.device),
                                torch.linspace(-1,1,W, device=pred.device), indexing='ij')
        rr = torch.sqrt(xx**2 + yy**2)
        mask = (rr >= self.cutoff).float().view(1,1,H,W)
        hp = torch.fft.ifft2(fx*mask, norm='ortho').real
        ht = torch.fft.ifft2(fy*mask, norm='ortho').real
        return (hp - ht).abs().mean() if self.mode=='l1' else (hp - ht).pow(2).mean()

class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features.eval()
        for p in vgg.parameters(): p.requires_grad_(False)
        self.slice1 = nn.Sequential(*list(vgg.children())[:2])
        self.slice2 = nn.Sequential(*list(vgg.children())[2:7])
        self.slice3 = nn.Sequential(*list(vgg.children())[7:12])
        self.slice4 = nn.Sequential(*list(vgg.children())[12:21])
    def forward(self, pred, target):
        def norm(x): return (x - 0.5) * 2.0
        x = norm(pred); y = norm(target)
        feats_x, feats_y = [], []
        for sl in (self.slice1, self.slice2, self.slice3, self.slice4):
            x = sl(x); y = sl(y)
            feats_x.append(x); feats_y.append(y)
        loss = 0.0
        for fx, fy in zip(feats_x, feats_y):
            loss += (F.normalize(fx, dim=1) - F.normalize(fy, dim=1)).pow(2).mean()
        return loss

class CompositeLoss(nn.Module):
    def __init__(self, l_pix=0.5, l_grad=0.05, l_freq=0.05, l_perc=0.10, pixel_mode='l1', freq_cutoff=0.20):
        super().__init__()
        self.l_pix = l_pix; self.l_grad = l_grad; self.l_freq = l_freq; self.l_perc = l_perc
        self.pix = PixelLoss(pixel_mode)
        self.grad = GradientLoss()
        self.freq = FrequencyLoss(freq_cutoff, 'l1')
        self.perc = PerceptualLoss()
    def forward(self, pred, target):
        loss = 0.0
        if self.l_pix  > 0: loss += self.l_pix  * self.pix(pred, target)
        if self.l_grad > 0: loss += self.l_grad * self.grad(pred, target)
        if self.l_freq > 0: loss += self.l_freq * self.freq(pred, target)
        if self.l_perc> 0: loss += self.l_perc* self.perc(pred, target)
        return loss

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
