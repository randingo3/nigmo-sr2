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
    padding_mode: str = "border",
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
    """BasicVSR++ adapted to this repository and x1/x2/x4 scaling."""

    BRANCHES = ("backward_1", "forward_1", "backward_2", "forward_2")

    def __init__(
        self,
        scale: int = 2,
        mid_channels: int = 64,
        num_blocks: int = 7,
        feat_blocks: int = 5,
        reconstruction_blocks: int = 5,
        deform_groups: int = 16,
        max_residue_magnitude: float = 10.0,
    ):
        super().__init__()
        if scale not in (1, 2, 4):
            raise ValueError("This repo adaptation currently supports scale 1, 2, or 4.")
        self.scale = int(scale)
        self.mid_channels = int(mid_channels)
        self.num_blocks = int(num_blocks)
        self.feat_blocks = int(feat_blocks)
        self.reconstruction_blocks = int(reconstruction_blocks)
        self.deform_groups = int(deform_groups)
        self.max_residue_magnitude = float(max_residue_magnitude)

        self.spynet = SPyNet()
        self.feat_extract = ResidualBlocksWithInputConv(3, mid_channels, feat_blocks)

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

        if scale == 4:
            self.upsample1 = PixelShufflePack(mid_channels, mid_channels, 2)
            self.upsample2 = PixelShufflePack(mid_channels, 64, 2)
            post_channels = 64
        elif scale == 2:
            # BasicVSR/++ x2 is the x4 head with one x2 PixelShuffle stage removed.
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

    def arch_config(self) -> Dict[str, object]:
        return {
            "scale": self.scale,
            "mid_channels": self.mid_channels,
            "num_blocks": self.num_blocks,
            "feat_blocks": self.feat_blocks,
            "reconstruction_blocks": self.reconstruction_blocks,
            "deform_groups": self.deform_groups,
            "max_residue_magnitude": self.max_residue_magnitude,
        }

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
                cond_n1 = flow_warp(feat_prop, flow_n1)

                feat_n2 = torch.zeros_like(feat_prop)
                flow_n2 = torch.zeros_like(flow_n1)
                cond_n2 = torch.zeros_like(cond_n1)

                if step_i > 1:
                    feat_n2 = out_branch[-2]
                    if "backward" in module_name:
                        # First-order current idx -> idx+1; previous flow links idx+1 -> idx+2.
                        flow_prev = flows[:, idx + 1]
                    else:
                        # First-order current idx -> idx-1; previous flow links idx-1 -> idx-2.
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
        # Official SPyNet path expects at least 64x64 LR input for robust pyramid use.
        if h < 64 or w < 64:
            raise ValueError(f"LR input must be at least 64x64; got {h}x{w}")

        spatial = self.feat_extract(lqs.reshape(-1, c, h, w))
        spatial = spatial.view(n, t, self.mid_channels, h, w)
        feats: Dict[str, List[torch.Tensor]] = {
            "spatial": [spatial[:, i] for i in range(t)]
        }

        flows_forward, flows_backward = self.compute_flow(lqs)
        self._propagate(feats, flows_backward, "backward_1")
        self._propagate(feats, flows_forward, "forward_1")
        self._propagate(feats, flows_backward, "backward_2")
        self._propagate(feats, flows_forward, "forward_2")
        return self._reconstruct(lqs, feats)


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
