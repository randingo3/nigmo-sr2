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
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torchvision.ops import deform_conv2d
except Exception as exc:  # pragma: no cover - environment-specific
    deform_conv2d = None
    _DEFORM_IMPORT_ERROR = exc
else:
    _DEFORM_IMPORT_ERROR = None


# -----------------------------------------------------------------------------
# Basic building blocks
# -----------------------------------------------------------------------------


class ResidualBlockNoBN(nn.Module):
    def __init__(self, channels: int = 64, res_scale: float = 1.0):
        super().__init__()
        self.res_scale = float(res_scale)
        self.conv1 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.relu = nn.ReLU(inplace=True)

        # Match BasicSR/MMEditing ResidualBlockNoBN initialization: Kaiming
        # normal weights scaled by 0.1, zero bias. This keeps deep residual
        # backbones close to identity at initialization.
        for conv in (self.conv1, self.conv2):
            nn.init.kaiming_normal_(conv.weight)
            with torch.no_grad():
                conv.weight.mul_(0.1)
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.conv2(self.relu(self.conv1(x))) * self.res_scale
        return x + res


class ResidualBlocksWithInputConv(nn.Module):
    """Input projection + LeakyReLU + residual blocks, as used by BasicVSR++."""

    def __init__(self, in_channels: int, out_channels: int, num_blocks: int):
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, 3, 1, 1),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
        ]
        layers.extend(ResidualBlockNoBN(out_channels, res_scale=1.0) for _ in range(num_blocks))
        self.main = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x)


class PixelShufflePack(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, scale: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels * scale * scale, 3, 1, 1)
        self.shuffle = nn.PixelShuffle(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shuffle(self.conv(x))


# -----------------------------------------------------------------------------
# Flow helpers / SPyNet
# -----------------------------------------------------------------------------


def flow_warp(
    x: torch.Tensor,
    flow: torch.Tensor,
    *,
    padding_mode: str = "zeros",
    align_corners: bool = True,
) -> torch.Tensor:
    """Warp x using pixel-space flow.

    Args:
        x: [N,C,H,W]
        flow: [N,2,H,W], channels are dx, dy in *pixels* from target to source.
    """
    n, _, h, w = x.shape
    if flow.shape[-2:] != (h, w):
        raise ValueError(f"flow spatial size {flow.shape[-2:]} != feature size {(h, w)}")

    yy, xx = torch.meshgrid(
        torch.arange(h, device=x.device, dtype=x.dtype),
        torch.arange(w, device=x.device, dtype=x.dtype),
        indexing="ij",
    )
    base = torch.stack((xx, yy), dim=-1).unsqueeze(0)  # [1,H,W,2]
    grid = base + flow.permute(0, 2, 3, 1)

    if w > 1:
        grid_x = 2.0 * grid[..., 0] / (w - 1) - 1.0
    else:
        grid_x = torch.zeros_like(grid[..., 0])
    if h > 1:
        grid_y = 2.0 * grid[..., 1] / (h - 1) - 1.0
    else:
        grid_y = torch.zeros_like(grid[..., 1])
    grid_norm = torch.stack((grid_x, grid_y), dim=-1)

    return F.grid_sample(
        x,
        grid_norm,
        mode="bilinear",
        padding_mode=padding_mode,
        align_corners=align_corners,
    )


class SPyNetConvModule(nn.Module):
    """Minimal MMCV ConvModule-compatible wrapper used by official SPyNet.

    Keeping the convolution under ``.conv`` intentionally matches the state-dict
    names in OpenMMLab's official SPyNet checkpoint, without requiring MMCV.
    """

    def __init__(self, in_channels: int, out_channels: int, activate: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 7, 1, 3, bias=True)
        self.activate = nn.ReLU(inplace=False) if activate else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activate(self.conv(x))


class SPyNetBasicModule(nn.Module):
    def __init__(self):
        super().__init__()
        # Mirrors the official OpenMMLab SPyNet layout:
        # five ConvModules indexed 0..4, each convolution stored under `.conv`.
        self.basic_module = nn.Sequential(
            SPyNetConvModule(8, 32),
            SPyNetConvModule(32, 64),
            SPyNetConvModule(64, 32),
            SPyNetConvModule(32, 16),
            SPyNetConvModule(16, 2, activate=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.basic_module(x)


class SPyNet(nn.Module):
    """SPyNet implementation compatible with BasicVSR/BasicVSR++ weights."""

    OFFICIAL_URL = (
        "https://download.openmmlab.com/mmediting/restorers/basicvsr/"
        "spynet_20210409-c6c1bd09.pth"
    )

    def __init__(self):
        super().__init__()
        self.basic_module = nn.ModuleList([SPyNetBasicModule() for _ in range(6)])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @staticmethod
    def _unwrap_state_dict(obj) -> Dict[str, torch.Tensor]:
        if isinstance(obj, dict):
            for key in ("state_dict", "params", "model", "generator", "G"):
                if isinstance(obj.get(key), dict):
                    obj = obj[key]
                    break
        if not isinstance(obj, dict):
            raise ValueError("SPyNet checkpoint does not contain a state_dict")

        out: Dict[str, torch.Tensor] = {}
        for key, value in obj.items():
            if not isinstance(value, torch.Tensor):
                continue
            k = key
            # Accept standalone SPyNet checkpoints and SPyNet nested in a full generator.
            # Strip common wrappers repeatedly, e.g.
            # module.generator.spynet.basic_module...
            prefixes = (
                "module.",
                "generator.spynet.",
                "model.spynet.",
                "spynet.",
            )
            changed = True
            while changed:
                changed = False
                for prefix in prefixes:
                    if k.startswith(prefix):
                        k = k[len(prefix):]
                        changed = True
                        break
            if k.startswith("basic_module.") or k in ("mean", "std"):
                out[k] = value
        return out

    def load_pretrained(self, source: str = "auto", map_location: str = "cpu") -> Tuple[List[str], List[str]]:
        if source in (None, "", "none", "None"):
            return [], []
        if source == "auto":
            print(f"[spynet] downloading/loading official weights: {self.OFFICIAL_URL}")
            obj = torch.hub.load_state_dict_from_url(
                self.OFFICIAL_URL,
                map_location=map_location,
                progress=True,
                check_hash=False,
            )
        else:
            print(f"[spynet] loading weights: {source}")
            obj = torch.load(source, map_location=map_location)

        sd = self._unwrap_state_dict(obj)
        if not any(k.startswith("basic_module.") for k in sd):
            raise RuntimeError("No compatible SPyNet weights were found in the supplied checkpoint.")
        inc = self.load_state_dict(sd, strict=False)
        # mean/std are buffers and are intentionally allowed to be absent.
        missing_bad = [k for k in inc.missing_keys if k not in ("mean", "std")]
        if missing_bad:
            raise RuntimeError(f"SPyNet checkpoint is incomplete; missing {missing_bad[:8]}")
        print(
            f"[spynet] loaded | missing={len(inc.missing_keys)} "
            f"unexpected={len(inc.unexpected_keys)}"
        )
        return list(inc.missing_keys), list(inc.unexpected_keys)

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean.to(dtype=x.dtype)) / self.std.to(dtype=x.dtype)

    def process(self, ref: torch.Tensor, supp: torch.Tensor) -> torch.Tensor:
        ref_pyr = [self.preprocess(ref)]
        supp_pyr = [self.preprocess(supp)]
        for _ in range(5):
            ref_pyr.insert(0, F.avg_pool2d(ref_pyr[0], 2, 2, count_include_pad=False))
            supp_pyr.insert(0, F.avg_pool2d(supp_pyr[0], 2, 2, count_include_pad=False))

        flow = ref_pyr[0].new_zeros(
            ref_pyr[0].size(0),
            2,
            int(math.floor(ref_pyr[0].size(2) / 2.0)),
            int(math.floor(ref_pyr[0].size(3) / 2.0)),
        )

        for level in range(len(ref_pyr)):
            up = F.interpolate(flow, scale_factor=2, mode="bilinear", align_corners=True) * 2.0
            if up.size(2) != ref_pyr[level].size(2):
                up = F.pad(up, [0, 0, 0, 1], mode="replicate")
            if up.size(3) != ref_pyr[level].size(3):
                up = F.pad(up, [0, 1, 0, 0], mode="replicate")
            warped = flow_warp(supp_pyr[level], up, padding_mode="border", align_corners=True)
            flow = self.basic_module[level](torch.cat([ref_pyr[level], warped, up], dim=1)) + up
        return flow

    def forward(self, ref: torch.Tensor, supp: torch.Tensor) -> torch.Tensor:
        if ref.shape != supp.shape:
            raise ValueError(f"SPyNet input shapes differ: {ref.shape} vs {supp.shape}")
        h, w = ref.shape[-2:]
        h_floor = int(math.ceil(h / 32.0) * 32)
        w_floor = int(math.ceil(w / 32.0) * 32)
        ref_r = F.interpolate(ref, size=(h_floor, w_floor), mode="bilinear", align_corners=False)
        supp_r = F.interpolate(supp, size=(h_floor, w_floor), mode="bilinear", align_corners=False)
        flow = self.process(ref_r, supp_r)
        flow = F.interpolate(flow, size=(h, w), mode="bilinear", align_corners=False)
        flow[:, 0] *= float(w) / float(w_floor)
        flow[:, 1] *= float(h) / float(h_floor)
        return flow


# -----------------------------------------------------------------------------
# BasicVSR++ alignment / network
# -----------------------------------------------------------------------------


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

    def compute_flow(self, lqs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        n, t, c, h, w = lqs.shape
        if t < 2:
            empty = lqs.new_zeros(n, 0, 2, h, w)
            return empty, empty
        lqs_1 = lqs[:, :-1].reshape(-1, c, h, w)
        lqs_2 = lqs[:, 1:].reshape(-1, c, h, w)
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

    def _reconstruct(self, lqs: torch.Tensor, feats: Dict[str, List[torch.Tensor]]) -> torch.Tensor:
        outputs: List[torch.Tensor] = []
        t = lqs.size(1)
        for i in range(t):
            hr = torch.cat(
                [feats["spatial"][i]] + [feats[name][i] for name in self.BRANCHES],
                dim=1,
            )
            hr = self.reconstruction(hr)
            if self.upsample1 is not None:
                hr = self.lrelu(self.upsample1(hr))
            if self.upsample2 is not None:
                hr = self.lrelu(self.upsample2(hr))
            hr = self.lrelu(self.conv_hr(hr))
            hr = self.conv_last(hr)

            if self.scale == 1:
                base = lqs[:, i]
            else:
                base = F.interpolate(
                    lqs[:, i],
                    scale_factor=self.scale,
                    mode="bilinear",
                    align_corners=False,
                )
            outputs.append(hr + base)
        return torch.stack(outputs, dim=1)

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


def _feature_body_prefix(scale: int, propagation_mode: str) -> str:
    down = 1 if propagation_mode == "native" else 4 // int(scale)
    if down == 1:
        return "feat_extract.main."
    # Each stride-2 stage contributes Conv + LeakyReLU = two Sequential slots;
    # the ResidualBlocksWithInputConv body is appended after those slots.
    return f"feat_extract.{2 * int(math.log2(down))}.main."


def load_pretrained_flexible(
    model: BasicVSRPlusPlusRepo,
    obj,
) -> Tuple[torch.nn.modules.module._IncompatibleKeys, Dict[str, object]]:
    """Load a repo-native checkpoint as pretraining, including cross-mode use.

    Same-name/same-shape tensors are transferred first. Across propagation
    modes, the first RGB feature convolution and the ResidualBlockNoBN stack are
    additionally mapped between the native and downsampled extractor layouts.
    New downsampling/body-projection/upsampling layers remain freshly initialized.
    This is intentionally for ``--pretrained``; exact ``--resume`` stays strict.
    """
    src = extract_generator_state(obj)
    src_arch = obj.get("arch", {}) if isinstance(obj, dict) else {}
    src_scale = int(src_arch.get("scale", model.scale))
    src_mode = str(src_arch.get("propagation_mode", "native"))
    dst = model.state_dict()
    selected: Dict[str, torch.Tensor] = {}

    # Straight transfer for the large shared majority of the network.
    for k, v in src.items():
        if k in dst and dst[k].shape == v.shape:
            selected[k] = v

    # Mode-aware feature extractor transfer.
    if src_mode != model.propagation_mode or src_scale != model.scale:
        src_down = 1 if src_mode == "native" else 4 // src_scale
        dst_down = model.propagation_downsample

        src_rgb_prefix = "feat_extract.main.0" if src_down == 1 else "feat_extract.0"
        dst_rgb_prefix = "feat_extract.main.0" if dst_down == 1 else "feat_extract.0"
        for suffix in ("weight", "bias"):
            sk = f"{src_rgb_prefix}.{suffix}"
            dk = f"{dst_rgb_prefix}.{suffix}"
            if sk in src and dk in dst and src[sk].shape == dst[dk].shape:
                selected[dk] = src[sk]

        src_body = _feature_body_prefix(src_scale, src_mode)
        dst_body = _feature_body_prefix(model.scale, model.propagation_mode)
        # Index 0 is the body's input projection; it changes 3->C vs C->C
        # across modes. Residual blocks start at Sequential index 2 and are
        # logically equivalent, so map those explicitly.
        for sk, v in src.items():
            if not sk.startswith(src_body):
                continue
            tail = sk[len(src_body):]
            first = tail.split(".", 1)[0]
            if not first.isdigit() or int(first) < 2:
                continue
            dk = dst_body + tail
            if dk in dst and dst[dk].shape == v.shape:
                selected[dk] = v

    inc = model.load_state_dict(selected, strict=False)
    total_dst = sum(v.numel() for v in dst.values())
    loaded_dst = sum(dst[k].numel() for k in selected)
    info: Dict[str, object] = {
        "source_arch": src_arch,
        "source_mode": src_mode,
        "source_scale": src_scale,
        "loaded_tensors": len(selected),
        "source_tensors": len(src),
        "loaded_fraction": loaded_dst / max(1, total_dst),
        "missing": list(inc.missing_keys),
        "unexpected": list(inc.unexpected_keys),
    }
    return inc, info


def extract_generator_state(obj) -> Dict[str, torch.Tensor]:
    if isinstance(obj, dict):
        for key in ("G", "generator", "model", "state_dict"):
            if isinstance(obj.get(key), dict):
                obj = obj[key]
                break
    if not isinstance(obj, dict):
        raise ValueError("checkpoint does not contain a generator state_dict")
    out = {}
    for k, v in obj.items():
        if not isinstance(v, torch.Tensor):
            continue
        kk = k[7:] if k.startswith("module.") else k
        # Accept MMagic-style 'generator.' prefix when useful.
        if kk.startswith("generator."):
            kk = kk[len("generator."):]
        out[kk] = v
    return out


def load_basicvsrpp_checkpoint(
    model: BasicVSRPlusPlusRepo,
    path: str,
    *,
    strict: bool = True,
    map_location: str = "cpu",
):
    obj = torch.load(path, map_location=map_location)
    sd = extract_generator_state(obj)
    inc = model.load_state_dict(sd, strict=strict)
    print(
        f"[load] {os.path.basename(path)} | missing={len(inc.missing_keys)} "
        f"unexpected={len(inc.unexpected_keys)}"
    )
    return obj, inc
