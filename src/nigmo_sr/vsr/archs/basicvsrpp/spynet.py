"""SPyNet optical flow, compatible with the official BasicVSR/BasicVSR++ weights."""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ....common.flow import flow_warp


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
