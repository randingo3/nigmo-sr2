"""Loading repo-native BasicVSR++ checkpoints, including across propagation modes."""
from __future__ import annotations

import math
import os
from typing import Dict, Tuple

import torch

from ....common.checkpoint import extract_generator_state as _extract_any
from .model import BasicVSRPlusPlusRepo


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
    """Generator weights from any checkpoint; also accepts MMagic-style ``generator.`` prefixes."""
    return _extract_any(obj, strip=("module.", "generator."))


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
