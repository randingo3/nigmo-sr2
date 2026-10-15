"""Sobel-gradient losses.

Two historically different implementations share this name:

* ``variant="xy"`` (SISR): Sobel x and y compared separately, reflect padding,
  L1 or L2.
* ``variant="magnitude"`` (VSR): Sobel magnitude (kernel / 4), zero padding, L1.

They produce different values, so each training stack keeps its own default.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientLoss(nn.Module):
    def __init__(self, mode="l1", variant="xy"):
        super().__init__()
        assert mode in {"l1", "l2"}
        assert variant in {"xy", "magnitude"}
        self.mode = mode
        self.variant = variant
        kx = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32)
        ky = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=torch.float32)
        self.register_buffer("kx", kx[None, None, :, :])
        self.register_buffer("ky", ky[None, None, :, :])

    def grads(self, x):
        c = x.shape[1]
        kx = self.kx.repeat(c, 1, 1, 1)
        ky = self.ky.repeat(c, 1, 1, 1)
        x = F.pad(x, (1, 1, 1, 1), mode="reflect")
        gx = F.conv2d(x, kx, groups=c)
        gy = F.conv2d(x, ky, groups=c)
        return gx, gy

    def _magnitude_loss(self, pred, target):
        sobel_x = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3) / 4.0
        sobel_y = sobel_x.transpose(2, 3)

        def grad(img):
            gx = F.conv2d(img, sobel_x.repeat(3, 1, 1, 1), padding=1, groups=3)
            gy = F.conv2d(img, sobel_y.repeat(3, 1, 1, 1), padding=1, groups=3)
            return torch.sqrt(gx * gx + gy * gy + 1e-6)

        return F.l1_loss(grad(pred), grad(target))

    def forward(self, pred, target):
        if self.variant == "magnitude":
            return self._magnitude_loss(pred, target)
        pgx, pgy = self.grads(pred)
        tgx, tgy = self.grads(target)
        if self.mode == "l1":
            return F.l1_loss(pgx, tgx) + F.l1_loss(pgy, tgy)
        return F.mse_loss(pgx, tgx) + F.mse_loss(pgy, tgy)
