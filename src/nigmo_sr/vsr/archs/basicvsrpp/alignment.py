"""Flow-guided second-order deformable alignment (DCNv2 via torchvision.ops)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

try:
    from torchvision.ops import deform_conv2d
except Exception as exc:  # pragma: no cover - environment-specific
    deform_conv2d = None
    _DEFORM_IMPORT_ERROR = exc
else:
    _DEFORM_IMPORT_ERROR = None


class SecondOrderDeformableAlignment(nn.Module):
    """Flow-guided second-order modulated deformable alignment.

    This mirrors BasicVSR++'s DCNv2 alignment but calls torchvision's operator.
    """

    def __init__(
        self,
        channels: int = 64,
        deform_groups: int = 16,
        max_residue_magnitude: float = 10.0,
    ):
        super().__init__()
        if deform_conv2d is None:
            raise RuntimeError(
                "torchvision.ops.deform_conv2d is unavailable. Install a torchvision build "
                "matching your PyTorch/CUDA version. Original import error: "
                f"{_DEFORM_IMPORT_ERROR}"
            )
        if deform_groups < 2 or deform_groups % 2 != 0:
            raise ValueError(
                f"deform_groups must be an even integer >= 2 for second-order alignment, got {deform_groups}"
            )
        if channels % deform_groups != 0:
            raise ValueError(f"channels={channels} must be divisible by deform_groups={deform_groups}")

        self.channels = channels
        self.deform_groups = deform_groups
        self.max_residue_magnitude = float(max_residue_magnitude)

        # The DCN consumes [first-order feat, second-order feat] = 2C channels.
        self.weight = nn.Parameter(torch.empty(channels, 2 * channels, 3, 3))
        self.bias = nn.Parameter(torch.zeros(channels))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        # cond = [warped n1, current spatial, warped n2] = 3C, then two flows = +4.
        self.conv_offset = nn.Sequential(
            nn.Conv2d(3 * channels + 4, channels, 3, 1, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, 27 * deform_groups, 3, 1, 1),
        )
        nn.init.zeros_(self.conv_offset[-1].weight)
        nn.init.zeros_(self.conv_offset[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        extra_feat: torch.Tensor,
        flow_1: torch.Tensor,
        flow_2: torch.Tensor,
    ) -> torch.Tensor:
        out = self.conv_offset(torch.cat([extra_feat, flow_1, flow_2], dim=1))
        o1, o2, mask = torch.chunk(out, 3, dim=1)

        offset = self.max_residue_magnitude * torch.tanh(torch.cat([o1, o2], dim=1))
        offset_1, offset_2 = torch.chunk(offset, 2, dim=1)

        # Deformable-conv offsets are (dy, dx), while flow channels are (dx, dy).
        f1 = flow_1.flip(1).repeat(1, offset_1.size(1) // 2, 1, 1)
        f2 = flow_2.flip(1).repeat(1, offset_2.size(1) // 2, 1, 1)
        offset = torch.cat([offset_1 + f1, offset_2 + f2], dim=1)
        mask = torch.sigmoid(mask)

        return deform_conv2d(
            x,
            offset,
            self.weight,
            self.bias,
            stride=(1, 1),
            padding=(1, 1),
            dilation=(1, 1),
            mask=mask,
        )
