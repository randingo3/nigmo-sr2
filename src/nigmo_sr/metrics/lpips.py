"""LPIPS metric (official `lpips` package if installed: `pip install nigmo-sr[lpips]`)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class LPIPSWrapper(nn.Module):
    """
    Wrapper that uses the official 'lpips' package if available; otherwise falls back
    to a VGG19-based LPIPS-like metric (no learned weights).
    Inputs must be in [0,1]. We’ll normalize to [-1,1] internally as LPIPS expects.
    """
    def __init__(self, net: str = "vgg", pretrained=True, device="cuda"):
        super().__init__()
        self.device = device
        self.official = None
        try:
            import lpips  # pip install lpips
            self.official = lpips.LPIPS(net=net)  # 'alex'|'vgg'|'squeeze'
            if device:
                self.official = self.official.to(device)
            self.official.eval()
        except Exception:
            # Fallback: VGG19 features + l2 diffs
            from torchvision.models import vgg19, VGG19_Weights
            vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features.eval()
            for p in vgg.parameters(): p.requires_grad = False
            # feature taps roughly mirroring LPIPS layers
            self.slice1 = nn.Sequential(*[vgg[i] for i in range(0, 4)])   # relu1_1
            self.slice2 = nn.Sequential(*[vgg[i] for i in range(4, 9)])   # relu2_1
            self.slice3 = nn.Sequential(*[vgg[i] for i in range(9, 18)])  # relu3_1
            self.slice4 = nn.Sequential(*[vgg[i] for i in range(18, 27)]) # relu4_1
            self.register_buffer("mean", torch.tensor([0.485,0.456,0.406]).view(1,3,1,1))
            self.register_buffer("std",  torch.tensor([0.229,0.224,0.225]).view(1,3,1,1))
            self.official = None
            if device:
                self.to(device)

    def forward(self, x, y):
        # x,y: Bx3xHxW in [0,1]
        if self.official is not None:
            # Official LPIPS expects [-1,1]
            x_in = x * 2 - 1
            y_in = y * 2 - 1
            with torch.no_grad():
                d = self.official(x_in, y_in)  # returns Bx1x1x1
            return d.view(d.size(0))
        # Fallback: VGG features L2 diffs
        # Normalize to ImageNet stats
        mean = self.mean.to(device=x.device, dtype=x.dtype)
        std = self.std.to(device=x.device, dtype=x.dtype)
        x = (x - mean) / std
        y = (y - mean) / std
        with torch.no_grad():
            feats_x = []
            feats_y = []
            z = x
            z2 = y
            for sl in (self.slice1, self.slice2, self.slice3, self.slice4):
                z = sl(z); z2 = sl(z2)
                feats_x.append(z); feats_y.append(z2)
            dists = []
            for fx, fy in zip(feats_x, feats_y):
                # channelwise unit-normalize like LPIPS
                fxn = F.normalize(fx, dim=1)
                fyn = F.normalize(fy, dim=1)
                d = (fxn - fyn).pow(2).mean(dim=1)  # BxHxW
                dists.append(d.mean(dim=(1,2)))     # B
            d_total = torch.stack(dists, dim=1).mean(dim=1)  # average across layers
        return d_total
