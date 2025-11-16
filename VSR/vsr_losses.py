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
    def __init__(self, scale=2):
        super().__init__()
        self.scale = scale
        self.flow = _LRFlow(ch=3)
    def forward(self, sr_center, sr_prev=None, sr_next=None, lr_prev=None, lr_next=None):
        loss = 0.0; cnt = 0
        if (sr_prev is not None) and (lr_prev is not None):
            f = self.flow(lr_prev, F.interpolate(sr_center, size=lr_prev.shape[-2:], mode='area'))
            f_up = F.interpolate(f, scale_factor=self.scale, mode='bilinear', align_corners=False) * self.scale
            warped = _warp(sr_prev, f_up)
            loss = loss + F.l1_loss(warped, sr_center); cnt += 1
        if (sr_next is not None) and (lr_next is not None):
            f = self.flow(lr_next, F.interpolate(sr_center, size=lr_next.shape[-2:], mode='area'))
            f_up = F.interpolate(f, scale_factor=self.scale, mode='bilinear', align_corners=False) * self.scale
            warped = _warp(sr_next, f_up)
            loss = loss + F.l1_loss(warped, sr_center); cnt += 1
        return loss / max(cnt, 1)

#CHROMA LOSSES
def rgb_to_ycbcr(img):  # img in [0,1], shape [B,3,H,W]
    r, g, b = img[:,0:1], img[:,1:2], img[:,2:3]
    y  = 0.299*r + 0.587*g + 0.114*b
    cb = -0.168736*r - 0.331264*g + 0.5*b + 0.5
    cr =  0.5*r - 0.418688*g - 0.081312*b + 0.5
    return torch.clamp(torch.cat([y, cb, cr], dim=1), 0.0, 1.0)

def _srgb_to_linear(x):
    a = 0.055
    return torch.where(x <= 0.04045, x / 12.92, ((x + a) / (1 + a)) ** 2.4)

def rgb_to_lab(img):  # img in [0,1], [B,3,H,W], D65/2°
    # sRGB -> linear RGB
    rgb = _srgb_to_linear(img.clamp(0,1))
    r, g, b = rgb[:,0:1], rgb[:,1:2], rgb[:,2:3]
    # linear RGB -> XYZ (sRGB, D65)
    X = 0.4124564*r + 0.3575761*g + 0.1804375*b
    Y = 0.2126729*r + 0.7151522*g + 0.0721750*b
    Z = 0.0193339*r + 0.1191920*g + 0.9503041*b
    # normalize by white
    Xn, Yn, Zn = 0.95047, 1.00000, 1.08883
    x, y, z = X / Xn, Y / Yn, Z / Zn
    eps = 216/24389
    kappa = 24389/27
    def f(t):
        return torch.where(t > eps, t ** (1/3), (kappa * t + 16) / 116)
    fx, fy, fz = f(x), f(y), f(z)
    L = 116*fy - 16
    a = 500*(fx - fy)
    b = 200*(fy - fz)
    return torch.cat([L, a, b], dim=1)  # [B,3,H,W]

# ---------- Chroma & ΔE losses ----------
class YCbCrWeightedLoss(nn.Module):
    """
    L = w_y * |Yp-Yt| + w_cbcr * (|Cbp-Cbt| + |Crp-Crt|)/2
    """
    def __init__(self, w_y=0.4, w_cbcr=0.8, mode="l1"):
        super().__init__()
        self.w_y = w_y
        self.w_c = w_cbcr
        self.mode = mode

    def forward(self, pred, target):
        p = rgb_to_ycbcr(pred); t = rgb_to_ycbcr(target)
        if self.mode == "l2":
            L = F.mse_loss(p[:,0:1], t[:,0:1])
            Cb = F.mse_loss(p[:,1:2], t[:,1:2])
            Cr = F.mse_loss(p[:,2:3], t[:,2:3])
        else:
            L = F.l1_loss(p[:,0:1], t[:,0:1])
            Cb = F.l1_loss(p[:,1:2], t[:,1:2])
            Cr = F.l1_loss(p[:,2:3], t[:,2:3])
        return self.w_y * L + self.w_c * 0.5 * (Cb + Cr)

class LabSmoothL1Loss(nn.Module):
    """
    Compute SmoothL1 on Lab channels with normalization.
    L is scaled to [0,1] (÷100), a/b scaled to roughly [-1,1] (÷110).
    """
    def __init__(self, w_L=0.3, w_ab=0.7, beta=1.0):
        super().__init__()
        self.w_L, self.w_ab = w_L, w_ab
        self.beta = beta
        self.smoothl1 = nn.SmoothL1Loss(beta=beta)

    def forward(self, pred, target):
        with torch.cuda.amp.autocast(enabled=False):
            lp = rgb_to_lab(pred.float().clamp(0,1))
            lt = rgb_to_lab(target.float().clamp(0,1))
            # normalize
            Lp, ap, bp = lp[:,0:1]/100.0, lp[:,1:2]/110.0, lp[:,2:3]/110.0
            Lt, at, bt = lt[:,0:1]/100.0, lt[:,1:2]/110.0, lt[:,2:3]/110.0
            l_loss  = self.smoothl1(Lp, Lt)
            ab_loss = 0.5*(self.smoothl1(ap, at) + self.smoothl1(bp, bt))
            return self.w_L*l_loss + self.w_ab*ab_loss

# ---------- Perceptual on Y-only wrapper ----------
class PerceptualLossY(nn.Module):
    """
    Wrap an existing VGG-based perceptual loss to operate on Y-channel only.
    """
    def __init__(self, base_vgg_loss):
        super().__init__()
        self.base = base_vgg_loss

    def forward(self, pred, target):
        # Extract Y and replicate to 3 channels for VGG
        py = rgb_to_ycbcr(pred)[:,0:1].repeat(1,3,1,1)
        ty = rgb_to_ycbcr(target)[:,0:1].repeat(1,3,1,1)
        return self.base(py, ty)