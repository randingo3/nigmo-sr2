"""VGG19 perceptual losses.

* ``variant="sisr"``: relu2_2 + relu3_3 features, ImageNet normalization, L1.
* ``variant="vsr"``: four feature slices (relu1_1 .. relu4_1), ImageNet
  normalization, squared distance between channel-normalized features.
* ``variant="vgg54"``: Real-ESRGAN-style 5-layer multi-scale VGG19 perceptual
  loss (conv1_2, conv2_2, conv3_4, conv4_4, conv5_4), ImageNet normalization, L1.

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
        assert variant in {"sisr", "vsr", "vgg54"}
        self.variant = variant
        vgg = _vgg_features(pretrained)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        if variant == "sisr":
            # slice till relu3_3 (layer indices per torchvision)
            self.slice1 = nn.Sequential(*[vgg[i] for i in range(0, 9)])   # up to relu2_2
            self.slice2 = nn.Sequential(*[vgg[i] for i in range(9, 16)])  # relu3_3 end
            self.w22 = weight_22
            self.w33 = weight_33
        elif variant == "vsr":
            children = list(vgg.children())
            self.slice1 = nn.Sequential(*children[:2])
            self.slice2 = nn.Sequential(*children[2:7])
            self.slice3 = nn.Sequential(*children[7:12])
            self.slice4 = nn.Sequential(*children[12:21])
        else:
            # vgg54 (Real-ESRGAN pre-ReLU conv1_2, conv2_2, conv3_4, conv4_4, conv5_4)
            children = list(vgg.children())
            self.slices = nn.ModuleList([
                nn.Sequential(*children[:3]),     # conv1_2 (idx 2)
                nn.Sequential(*children[3:8]),    # conv2_2 (idx 7)
                nn.Sequential(*children[8:17]),   # conv3_4 (idx 16)
                nn.Sequential(*children[17:26]),  # conv4_4 (idx 25)
                nn.Sequential(*children[26:35]),  # conv5_4 (idx 34)
            ])
            self.layer_weights = (0.1, 0.1, 1.0, 1.0, 1.0)

    def norm(self, x):
        mean = self.mean.to(device=x.device, dtype=x.dtype)
        std = self.std.to(device=x.device, dtype=x.dtype)
        return (x - mean) / std

    def _sisr(self, pred, target):
        p = self.norm(pred)
        f1p = self.slice1(p)
        f2p = self.slice2(f1p)
        with torch.no_grad():
            t = self.norm(target)
            f1t = self.slice1(t)
            f2t = self.slice2(f1t)
        return self.w22 * F.l1_loss(f1p, f1t) + self.w33 * F.l1_loss(f2p, f2t)

    def _vsr(self, pred, target):
        x = self.norm(pred)
        y = self.norm(target)
        loss = 0.0
        for sl in (self.slice1, self.slice2, self.slice3, self.slice4):
            x = sl(x)
            with torch.no_grad():
                y = sl(y)
            loss = loss + (F.normalize(x, dim=1) - F.normalize(y, dim=1)).pow(2).mean()
        return loss

    def _vgg54(self, pred, target):
        x = self.norm(pred)
        y = self.norm(target)
        loss = 0.0
        for w, sl in zip(self.layer_weights, self.slices):
            x = sl(x)
            with torch.no_grad():
                y = sl(y)
            loss = loss + w * F.l1_loss(x, y)
        return loss

    def forward(self, pred, target):
        if self.variant == "sisr":
            return self._sisr(pred, target)
        if self.variant == "vsr":
            return self._vsr(pred, target)
        return self._vgg54(pred, target)
