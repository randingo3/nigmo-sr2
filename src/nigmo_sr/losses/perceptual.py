"""VGG19 perceptual losses (two historical variants).

* ``variant="sisr"``: relu2_2 + relu3_3 features, ImageNet normalization, L1.
* ``variant="vsr"``: four feature slices (up to relu4_1), inputs mapped to
  [-1, 1], squared distance between channel-normalized features.

``pretrained=False`` skips the ImageNet weight download (tests, smoke runs).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import VGG19_Weights, vgg19


def _vgg_features(pretrained: bool):
    weights = VGG19_Weights.IMAGENET1K_V1 if pretrained else None
    vgg = vgg19(weights=weights).features.eval()
    for p in vgg.parameters():
        p.requires_grad_(False)
    return vgg


class PerceptualLoss(nn.Module):
    def __init__(self, variant="sisr", weight_22=1.0, weight_33=1.0, pretrained=True):
        super().__init__()
        assert variant in {"sisr", "vsr"}
        self.variant = variant
        vgg = _vgg_features(pretrained)
        if variant == "sisr":
            # slice till relu3_3 (layer indices per torchvision)
            self.slice1 = nn.Sequential(*[vgg[i] for i in range(0, 9)])   # up to relu2_2
            self.slice2 = nn.Sequential(*[vgg[i] for i in range(9, 16)])  # relu3_3 end
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
            self.w22 = weight_22
            self.w33 = weight_33
        else:
            children = list(vgg.children())
            self.slice1 = nn.Sequential(*children[:2])
            self.slice2 = nn.Sequential(*children[2:7])
            self.slice3 = nn.Sequential(*children[7:12])
            self.slice4 = nn.Sequential(*children[12:21])

    def norm(self, x):
        return (x - self.mean) / self.std

    def _sisr(self, pred, target):
        p = self.norm(pred); t = self.norm(target)
        f1p = self.slice1(p); f1t = self.slice1(t)
        f2p = self.slice2(f1p); f2t = self.slice2(f1t)
        return self.w22 * F.l1_loss(f1p, f1t) + self.w33 * F.l1_loss(f2p, f2t)

    def _vsr(self, pred, target):
        x = (pred - 0.5) * 2.0
        y = (target - 0.5) * 2.0
        loss = 0.0
        for sl in (self.slice1, self.slice2, self.slice3, self.slice4):
            x = sl(x); y = sl(y)
            loss += (F.normalize(x, dim=1) - F.normalize(y, dim=1)).pow(2).mean()
        return loss

    def forward(self, pred, target):
        return self._sisr(pred, target) if self.variant == "sisr" else self._vsr(pred, target)
