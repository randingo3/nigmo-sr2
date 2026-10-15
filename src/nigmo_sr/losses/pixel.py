import torch
import torch.nn as nn
import torch.nn.functional as F


class PixelLoss(nn.Module):
    def __init__(self, mode="l1"):
        super().__init__()
        assert mode in {"l1", "l2"}
        self.mode = mode

    def forward(self, pred, target):
        return F.l1_loss(pred, target) if self.mode == "l1" else F.mse_loss(pred, target)


def charbonnier(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.sqrt((pred - target).pow(2) + eps * eps).mean()
