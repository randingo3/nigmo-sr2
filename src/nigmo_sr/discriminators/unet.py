"""Spectral-norm U-Net discriminator (Real-ESRGAN style) for per-pixel real/fake feedback."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .patch import snconv


class UNetDiscriminatorSN(nn.Module):
    """Real-ESRGAN-style U-Net discriminator with spectral normalization.

    Produces a full-resolution ``[B, 1, H, W]`` per-pixel logit map and
    supports ``return_feats=True`` for feature-matching loss, matching
    ``PatchDiscriminator``'s call interface drop-in.
    """

    def __init__(self, in_ch=3, base=64, skip_connection=True, spectral=True):
        super().__init__()
        self.skip_connection = bool(skip_connection)

        self.conv0 = nn.Conv2d(in_ch, base, 3, 1, 1)
        # downsample path
        self.conv1 = snconv(base, base * 2, 4, 2, 1, spectral)
        self.conv2 = snconv(base * 2, base * 4, 4, 2, 1, spectral)
        self.conv3 = snconv(base * 4, base * 8, 4, 2, 1, spectral)
        # upsample path
        self.conv4 = snconv(base * 8, base * 4, 3, 1, 1, spectral)
        self.conv5 = snconv(base * 4, base * 2, 3, 1, 1, spectral)
        self.conv6 = snconv(base * 2, base, 3, 1, 1, spectral)
        # output refinement
        self.conv7 = snconv(base, base, 3, 1, 1, spectral)
        self.conv8 = snconv(base, base, 3, 1, 1, spectral)
        self.conv9 = nn.Conv2d(base, 1, 3, 1, 1)

    def forward(self, x, return_feats=False):
        x0 = F.leaky_relu(self.conv0(x), negative_slope=0.2, inplace=True)
        x1 = F.leaky_relu(self.conv1(x0), negative_slope=0.2, inplace=True)
        x2 = F.leaky_relu(self.conv2(x1), negative_slope=0.2, inplace=True)
        x3 = F.leaky_relu(self.conv3(x2), negative_slope=0.2, inplace=True)

        u3 = F.interpolate(x3, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        x4 = F.leaky_relu(self.conv4(u3), negative_slope=0.2, inplace=True)
        if self.skip_connection:
            x4 = x4 + x2

        u4 = F.interpolate(x4, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        x5 = F.leaky_relu(self.conv5(u4), negative_slope=0.2, inplace=True)
        if self.skip_connection:
            x5 = x5 + x1

        u5 = F.interpolate(x5, size=x0.shape[-2:], mode="bilinear", align_corners=False)
        x6 = F.leaky_relu(self.conv6(u5), negative_slope=0.2, inplace=True)
        if self.skip_connection:
            x6 = x6 + x0

        x7 = F.leaky_relu(self.conv7(x6), negative_slope=0.2, inplace=True)
        x8 = F.leaky_relu(self.conv8(x7), negative_slope=0.2, inplace=True)
        logits = self.conv9(x8)

        if return_feats:
            return logits, [x0, x1, x2, x3, x6, x8]
        return logits
