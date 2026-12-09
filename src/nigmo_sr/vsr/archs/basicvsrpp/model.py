"""Self-contained BasicVSR++-style generator for this VSR repo.

Core architecture follows BasicVSR++ closely:
  * SPyNet optical flow
  * four grid-propagation branches: backward_1, forward_1, backward_2, forward_2
  * second-order propagation
  * flow-guided modulated deformable alignment
  * 5-block reconstruction head
  * residual image upsampling

The main deliberate repo-specific extension is arbitrary x1/x2/x4 output scale.  The
original public BasicVSR++ implementation hard-codes x4 for low-resolution input;
for x2 we use a single PixelShuffle x2 stage, and for x1 no PixelShuffle stage.

MMCV is intentionally not required. torchvision.ops.deform_conv2d provides the
DCNv2-style modulated deformable convolution used here.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ....common.flow import flow_warp
from .alignment import SecondOrderDeformableAlignment
from .blocks import PixelShufflePack, ResidualBlocksWithInputConv
from .spynet import SPyNet


class BasicVSRPlusPlusRepo(nn.Module):
    """BasicVSR++ adapted to this repository and x1/x2/x4 scaling.

    ``propagation_mode='native'`` performs the expensive four-branch temporal
    grid at the input/LR resolution.

    ``propagation_mode='output_quarter'`` generalizes the legacy
    ``is_low_res_input=False`` design: the temporal grid always runs at one
    quarter of the *output* resolution. Therefore x1 uses two stride-2 feature
    convolutions, x2 uses one, and x4 uses none. Flow is estimated at the same
    propagation resolution and the reconstruction head upsamples from that grid
    to the requested output resolution.
    """

    BRANCHES = ("backward_1", "forward_1", "backward_2", "forward_2")
    PROPAGATION_MODES = ("native", "output_quarter")

    def __init__(
        self,
        scale: int = 2,
        mid_channels: int = 64,
        num_blocks: int = 7,
        feat_blocks: int = 5,
        reconstruction_blocks: int = 5,
        deform_groups: int = 16,
        max_residue_magnitude: float = 10.0,
        propagation_mode: str = "native",
    ):
        super().__init__()
        if scale not in (1, 2, 4):
            raise ValueError("This repo adaptation currently supports scale 1, 2, or 4.")
        if propagation_mode not in self.PROPAGATION_MODES:
            raise ValueError(
                f"propagation_mode must be one of {self.PROPAGATION_MODES}, got {propagation_mode!r}"
            )
        self.scale = int(scale)
        self.mid_channels = int(mid_channels)
        self.num_blocks = int(num_blocks)
        self.feat_blocks = int(feat_blocks)
        self.reconstruction_blocks = int(reconstruction_blocks)
        self.deform_groups = int(deform_groups)
        self.max_residue_magnitude = float(max_residue_magnitude)
        self.propagation_mode = str(propagation_mode)

        # output_quarter means temporal features live at output_resolution / 4.
        # For supported powers-of-two scales this gives x1 -> /4 input, x2 ->
        # /2 input, x4 -> native input. Native mode always uses /1 input.
        self.propagation_downsample = (
            1 if self.propagation_mode == "native" else 4 // self.scale
        )
        self.reconstruction_scale = self.scale * self.propagation_downsample
        if self.reconstruction_scale not in (1, 2, 4):
            raise AssertionError("internal reconstruction scale must be 1, 2, or 4")

        self.spynet = SPyNet()
        self.feat_extract = self._make_feature_extractor()

        self.deform_align = nn.ModuleDict()
        self.backbone = nn.ModuleDict()
        for i, name in enumerate(self.BRANCHES):
            self.deform_align[name] = SecondOrderDeformableAlignment(
                channels=mid_channels,
                deform_groups=deform_groups,
                max_residue_magnitude=max_residue_magnitude,
            )
            self.backbone[name] = ResidualBlocksWithInputConv(
                (2 + i) * mid_channels,
                mid_channels,
                num_blocks,
            )

        self.reconstruction = ResidualBlocksWithInputConv(
            5 * mid_channels,
            mid_channels,
            reconstruction_blocks,
        )

        # The head upsamples from the propagation grid to final output. In
        # output_quarter mode this is always x4, matching the legacy same-size
        # BasicVSR++ reconstruction strategy.
        if self.reconstruction_scale == 4:
            self.upsample1 = PixelShufflePack(mid_channels, mid_channels, 2)
            self.upsample2 = PixelShufflePack(mid_channels, 64, 2)
            post_channels = 64
        elif self.reconstruction_scale == 2:
            self.upsample1 = PixelShufflePack(mid_channels, 64, 2)
            self.upsample2 = None
            post_channels = 64
        else:
            self.upsample1 = None
            self.upsample2 = None
            post_channels = mid_channels

        self.conv_hr = nn.Conv2d(post_channels, 64, 3, 1, 1)
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def _make_feature_extractor(self) -> nn.Module:
        if self.propagation_downsample == 1:
            # Preserve the original repo-native key layout for native-mode
            # checkpoint compatibility.
            return ResidualBlocksWithInputConv(3, self.mid_channels, self.feat_blocks)

        layers: List[nn.Module] = []
        in_channels = 3
        stages = int(math.log2(self.propagation_downsample))
        for _ in range(stages):
            layers.extend([
                nn.Conv2d(in_channels, self.mid_channels, 3, 2, 1),
                nn.LeakyReLU(negative_slope=0.1, inplace=True),
            ])
            in_channels = self.mid_channels
        layers.append(
            ResidualBlocksWithInputConv(
                self.mid_channels, self.mid_channels, self.feat_blocks
            )
        )
        return nn.Sequential(*layers)

    def arch_config(self) -> Dict[str, object]:
        return {
            "name": "basicvsrpp",
            "scale": self.scale,
            "mid_channels": self.mid_channels,
            "num_blocks": self.num_blocks,
            "feat_blocks": self.feat_blocks,
            "reconstruction_blocks": self.reconstruction_blocks,
            "deform_groups": self.deform_groups,
            "max_residue_magnitude": self.max_residue_magnitude,
            "propagation_mode": self.propagation_mode,
            "propagation_downsample": self.propagation_downsample,
            "reconstruction_scale": self.reconstruction_scale,
        }

    def _propagation_rgb(self, lqs: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        if self.propagation_downsample == 1:
            return lqs
        n, t, c, _, _ = lqs.shape
        # Legacy same-size BasicVSR++ computes SPyNet on bicubically downsampled
        # RGB, not by estimating native flow then resizing it afterward.
        x = F.interpolate(
            lqs.reshape(-1, c, lqs.size(-2), lqs.size(-1)),
            size=size,
            mode="bicubic",
            align_corners=False,
        )
        return x.view(n, t, c, size[0], size[1])

    def compute_flow(self, lqs: torch.Tensor, flow_chunk: int | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
        n, t, c, h, w = lqs.shape
        if t < 2:
            empty = lqs.new_zeros(n, 0, 2, h, w)
            return empty, empty
        lqs_1 = lqs[:, :-1].reshape(-1, c, h, w)
        lqs_2 = lqs[:, 1:].reshape(-1, c, h, w)
        # During inference, chunk SPyNet pairs to cap VRAM on long HD clips.
        total = lqs_1.size(0)
        chunk = flow_chunk if flow_chunk is not None else (0 if self.training else 16)
        if chunk and total > chunk:
            bwd_parts = [self.spynet(lqs_1[i:i + chunk], lqs_2[i:i + chunk]) for i in range(0, total, chunk)]
            fwd_parts = [self.spynet(lqs_2[i:i + chunk], lqs_1[i:i + chunk]) for i in range(0, total, chunk)]
            flows_backward = torch.cat(bwd_parts, dim=0).view(n, t - 1, 2, h, w)
            flows_forward = torch.cat(fwd_parts, dim=0).view(n, t - 1, 2, h, w)
        else:
            # backward: align frame t+1 to t. forward: align frame t to t+1.
            flows_backward = self.spynet(lqs_1, lqs_2).view(n, t - 1, 2, h, w)
            flows_forward = self.spynet(lqs_2, lqs_1).view(n, t - 1, 2, h, w)
        return flows_forward, flows_backward

    def _propagate(
        self,
        feats: Dict[str, List[torch.Tensor]],
        flows: torch.Tensor,
        module_name: str,
    ) -> None:
        n = feats["spatial"][0].size(0)
        t = len(feats["spatial"])
        h, w = feats["spatial"][0].shape[-2:]

        if "backward" in module_name:
            frame_indices = list(range(t - 1, -1, -1))
        else:
            frame_indices = list(range(t))

        feat_prop = feats["spatial"][0].new_zeros(n, self.mid_channels, h, w)
        out_branch: List[torch.Tensor] = []

        for step_i, idx in enumerate(frame_indices):
            feat_current = feats["spatial"][idx]

            if step_i > 0:
                if "backward" in module_name:
                    flow_idx = idx
                else:
                    flow_idx = idx - 1
                flow_n1 = flows[:, flow_idx]
                # BasicVSR++ propagation uses zero padding. SPyNet itself calls
                # flow_warp(..., padding_mode='border') explicitly.
                cond_n1 = flow_warp(feat_prop, flow_n1)

                feat_n2 = torch.zeros_like(feat_prop)
                flow_n2 = torch.zeros_like(flow_n1)
                cond_n2 = torch.zeros_like(cond_n1)

                if step_i > 1:
                    feat_n2 = out_branch[-2]
                    if "backward" in module_name:
                        flow_prev = flows[:, idx + 1]
                    else:
                        flow_prev = flows[:, idx - 2]
                    flow_n2 = flow_n1 + flow_warp(flow_prev, flow_n1)
                    cond_n2 = flow_warp(feat_n2, flow_n2)

                cond = torch.cat([cond_n1, feat_current, cond_n2], dim=1)
                feat_pair = torch.cat([feat_prop, feat_n2], dim=1)
                feat_prop = self.deform_align[module_name](
                    feat_pair, cond, flow_n1, flow_n2
                )

            prior_branch_feats = [
                feats[k][idx]
                for k in feats.keys()
                if k not in ("spatial", module_name)
            ]
            backbone_in = torch.cat([feat_current] + prior_branch_feats + [feat_prop], dim=1)
            feat_prop = feat_prop + self.backbone[module_name](backbone_in)
            out_branch.append(feat_prop)

        if "backward" in module_name:
            out_branch.reverse()
        feats[module_name] = out_branch

    def _reconstruct_batch(self, hr_in: torch.Tensor, lq_in: torch.Tensor) -> torch.Tensor:
        hr = self.reconstruction(hr_in)
        if self.upsample1 is not None:
            hr = self.lrelu(self.upsample1(hr))
        if self.upsample2 is not None:
            hr = self.lrelu(self.upsample2(hr))
        hr = self.lrelu(self.conv_hr(hr))
        hr = self.conv_last(hr)
        if self.scale == 1:
            base = lq_in
        else:
            base = F.interpolate(
                lq_in,
                scale_factor=self.scale,
                mode="bilinear",
                align_corners=False,
            )
        return hr + base

    def _reconstruct(
        self,
        lqs: torch.Tensor,
        feats: Dict[str, List[torch.Tensor]],
        recon_chunk: int | None = None,
    ) -> torch.Tensor:
        n, t, c, h, w = lqs.shape
        # Batch all T frames during training for GPU occupancy; chunk in eval to cap HR VRAM.
        chunk = recon_chunk if recon_chunk is not None else (0 if self.training else 8)
        if not chunk or t <= chunk:
            hr_in = torch.cat(
                [torch.stack(feats["spatial"], dim=1)]
                + [torch.stack(feats[name], dim=1) for name in self.BRANCHES],
                dim=2,
            ).reshape(n * t, 5 * self.mid_channels, *feats["spatial"][0].shape[-2:])
            lq_in = lqs.reshape(n * t, c, h, w)
            out = self._reconstruct_batch(hr_in, lq_in)
            return out.view(n, t, c, out.size(-2), out.size(-1))

        outputs: List[torch.Tensor] = []
        for s in range(0, t, chunk):
            e = min(t, s + chunk)
            k = e - s
            hr_in = torch.cat(
                [torch.stack(feats["spatial"][s:e], dim=1)]
                + [torch.stack(feats[name][s:e], dim=1) for name in self.BRANCHES],
                dim=2,
            ).reshape(n * k, 5 * self.mid_channels, *feats["spatial"][0].shape[-2:])
            lq_in = lqs[:, s:e].reshape(n * k, c, h, w)
            out = self._reconstruct_batch(hr_in, lq_in)
            outputs.append(out.view(n, k, c, out.size(-2), out.size(-1)))
        return torch.cat(outputs, dim=1)

    def forward(self, lqs: torch.Tensor) -> torch.Tensor:
        """Args: lqs [B,T,3,H,W]. Returns [B,T,3,H*scale,W*scale]."""
        if lqs.ndim != 5 or lqs.size(2) != 3:
            raise ValueError(f"expected [B,T,3,H,W], got {tuple(lqs.shape)}")
        n, t, c, h, w = lqs.shape
        if t < 3:
            raise ValueError("BasicVSR++ second-order propagation needs at least 3 frames.")
        if h % self.propagation_downsample != 0 or w % self.propagation_downsample != 0:
            raise ValueError(
                f"{self.propagation_mode} requires LR H/W divisible by "
                f"{self.propagation_downsample}; got {h}x{w}"
            )

        spatial = self.feat_extract(lqs.reshape(-1, c, h, w))
        ph, pw = spatial.shape[-2:]
        if ph < 64 or pw < 64:
            raise ValueError(
                f"propagation/flow resolution must be at least 64x64; got {ph}x{pw}. "
                f"With mode={self.propagation_mode!r}, scale={self.scale}, this input "
                f"needs to be at least {64*self.propagation_downsample}x"
                f"{64*self.propagation_downsample}."
            )
        spatial = spatial.view(n, t, self.mid_channels, ph, pw)
        feats: Dict[str, List[torch.Tensor]] = {
            "spatial": [spatial[:, i] for i in range(t)]
        }

        flow_lqs = self._propagation_rgb(lqs, (ph, pw))
        flows_forward, flows_backward = self.compute_flow(flow_lqs)
        self._propagate(feats, flows_backward, "backward_1")
        self._propagate(feats, flows_forward, "forward_1")
        self._propagate(feats, flows_backward, "backward_2")
        self._propagate(feats, flows_forward, "forward_2")
        return self._reconstruct(lqs, feats)


# Short public name; the original class name stays importable.
BasicVSRPP = BasicVSRPlusPlusRepo
