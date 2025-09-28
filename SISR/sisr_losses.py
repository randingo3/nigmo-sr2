import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg19, VGG19_Weights

class PixelLoss(nn.Module):
    def __init__(self, mode="l1"):
        super().__init__()
        assert mode in {"l1","l2"}
        self.mode = mode
    def forward(self, pred, target):
        return F.l1_loss(pred, target) if self.mode=="l1" else F.mse_loss(pred, target)

class GradientLoss(nn.Module):
    """Sobel gradients; encourages edge fidelity (high-frequency detail)."""
    def __init__(self, mode="l1"):
        super().__init__()
        assert mode in {"l1","l2"}
        self.mode = mode
        kx = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=torch.float32)
        ky = torch.tensor([[1,2,1],[0,0,0],[-1,-2,-1]], dtype=torch.float32)
        self.register_buffer("kx", kx[None,None,:,:])
        self.register_buffer("ky", ky[None,None,:,:])
    def grads(self, x):
        c = x.shape[1]
        kx = self.kx.repeat(c,1,1,1)
        ky = self.ky.repeat(c,1,1,1)
        x = F.pad(x, (1,1,1,1), mode="reflect")
        gx = F.conv2d(x, kx, groups=c)
        gy = F.conv2d(x, ky, groups=c)
        return gx, gy
    def forward(self, pred, target):
        pgx, pgy = self.grads(pred)
        tgx, tgy = self.grads(target)
        if self.mode == "l1":
            return F.l1_loss(pgx, tgx) + F.l1_loss(pgy, tgy)
        else:
            return F.mse_loss(pgx, tgx) + F.mse_loss(pgy, tgy)

class FrequencyLoss(nn.Module):
    """
    Compare magnitude spectra above a cutoff (high-pass).
    cutoff in (0,1): e.g., 0.25 keeps top 75% highest frequencies.
    """
    def __init__(self, cutoff: float = 0.25, mode="l1"):
        super().__init__()
        assert 0.0 < cutoff < 1.0
        assert mode in {"l1","l2"}
        self.cutoff = cutoff
        self.mode = mode
    def forward(self, pred, target):
        # rfft2 over last two dims; compare magnitude
        P = torch.fft.rfft2(pred, norm="ortho")
        T = torch.fft.rfft2(target, norm="ortho")
        magP, magT = P.abs(), T.abs()

        # build radial high-pass mask
        B, C, H, W_r = magP.shape
        H_full = pred.shape[-2]
        W_full = pred.shape[-1]
        yy = torch.linspace(-1, 1, steps=H_full, device=pred.device).unsqueeze(1).expand(H_full, W_full)
        xx = torch.linspace(-1, 1, steps=W_full, device=pred.device).unsqueeze(0).expand(H_full, W_full)
        rr = torch.sqrt(xx*xx + yy*yy)  # 0 (center) to ~sqrt(2)
        rr = rr / rr.max()              # normalize to [0,1]
        hp = (rr >= self.cutoff).float()  # HxW
        # rfft width is W_full//2+1
        hp_r = hp[:, :W_r]

        hp_r = hp_r[None,None,:,:]  # 1x1xH x W_r
        if self.mode == "l1":
            loss = (hp_r * (magP - magT).abs()).mean()
        else:
            diff = hp_r * (magP - magT)
            loss = (diff*diff).mean()
        return loss

class PerceptualLoss(nn.Module):
    """VGG19 perceptual loss on relu2_2 and relu3_3."""
    def __init__(self, weight_22=1.0, weight_33=1.0):
        super().__init__()
        vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features.eval()
        for p in vgg.parameters(): p.requires_grad = False
        # slice till relu3_3 (layer indices per torchvision)
        self.slice1 = nn.Sequential(*[vgg[i] for i in range(0, 9)])   # up to relu2_2
        self.slice2 = nn.Sequential(*[vgg[i] for i in range(9, 16)])  # relu3_3 end
        self.register_buffer("mean", torch.tensor([0.485,0.456,0.406]).view(1,3,1,1))
        self.register_buffer("std",  torch.tensor([0.229,0.224,0.225]).view(1,3,1,1))
        self.w22 = weight_22
        self.w33 = weight_33
    def norm(self, x): return (x - self.mean) / self.std
    def forward(self, pred, target):
        p = self.norm(pred); t = self.norm(target)
        f1p = self.slice1(p); f1t = self.slice1(t)
        f2p = self.slice2(f1p); f2t = self.slice2(f1t)
        return self.w22*F.l1_loss(f1p, f1t) + self.w33*F.l1_loss(f2p, f2t)

class CompositeLoss(nn.Module):
    """
    Weighted sum of chosen terms. Example:
      loss = CompositeLoss(l_pix=1.0, l_grad=0.1, l_freq=0.05, l_perc=0.0)
    """
    def __init__(self, pixel_mode="l1",
                 l_pix=1.0, l_grad=0.0, l_freq=0.0, l_perc=0.0,
                 freq_cutoff=0.25):
        super().__init__()
        self.l_pix = l_pix
        self.l_grad = l_grad
        self.l_freq = l_freq
        self.l_perc = l_perc
        self.pix = PixelLoss(pixel_mode)
        self.grad = GradientLoss("l1")
        self.freq = FrequencyLoss(freq_cutoff, "l1")
        self.perc = PerceptualLoss()
    def forward(self, pred, target):
        loss = 0.0
        if self.l_pix  > 0: loss = loss + self.l_pix  * self.pix(pred, target)
        if self.l_grad > 0: loss = loss + self.l_grad * self.grad(pred, target)
        if self.l_freq > 0: loss = loss + self.l_freq * self.freq(pred, target)
        if self.l_perc> 0: loss = loss + self.l_perc* self.perc(pred, target)
        return loss
