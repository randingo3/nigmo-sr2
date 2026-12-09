"""VSR architectures, a registry, and building models from checkpoints.

Families:
  * ``vsrnet``     sliding-window VSR (temporal_mode offset_attn / stack_only)
  * ``propvsr``    bidirectional propagation VSR (+ optional causal refiner)
  * ``basicvsrpp`` BasicVSR++ (whole-clip recurrent)

``build_from_checkpoint`` resolves the configuration from, in order:
``overrides`` > checkpoint ``arch`` metadata > state-dict inference >
the checkpoint's saved ``train_config`` > constructor defaults.
"""
from __future__ import annotations

import inspect
import re
from typing import Any, Dict, Optional, Tuple

import torch

from ...common.checkpoint import arch_from_checkpoint, extract_generator_state
from .basicvsrpp import BasicVSRPP, BasicVSRPlusPlusRepo
from .propvsr import PropVSRNet
from .vsrnet import VSRNet

ARCHS = {"vsrnet": VSRNet, "propvsr": PropVSRNet, "basicvsrpp": BasicVSRPlusPlusRepo}

_TRUNK_RE = re.compile(r"^trunk\.(\d+)\.")


def detect_arch(sd: Dict[str, torch.Tensor]) -> str:
    if any(k.startswith("spynet.") for k in sd):
        return "basicvsrpp"
    if any(k.startswith(("flow.net.", "flow.levels.")) for k in sd):
        return "propvsr"
    if "feat.0.weight" in sd:
        return "vsrnet"
    raise ValueError("Unrecognised VSR checkpoint (no spynet./flow.net./feat.0 keys)")


def _max_index(sd, prefix: str, pos: int) -> int:
    idx = [int(k.split(".")[pos]) for k in sd if k.startswith(prefix) and k.split(".")[pos].isdigit()]
    return max(idx) + 1 if idx else 0


def trunk_depth(sd: Dict[str, torch.Tensor]) -> int:
    ids = {int(m.group(1)) for m in (_TRUNK_RE.match(k) for k in sd) if m}
    return max(ids) + 1 if ids else 0


def _ups_scale(sd, n_feats: int) -> int:
    convs = sorted({int(k.split(".")[1]) for k in sd if k.startswith("ups.") and k.endswith(".weight")})
    if not convs:
        return 1
    if len(convs) == 1 and sd[f"ups.{convs[0]}.weight"].shape[0] == 9 * n_feats:
        return 3
    return 2 ** len(convs)


def infer_config_from_state(sd: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    name = detect_arch(sd)
    if name == "basicvsrpp":
        return {"name": name}  # needs metadata or explicit overrides
    n_feats = int(sd["feat.0.weight"].shape[0])
    cfg: Dict[str, Any] = {"name": name, "n_feats": n_feats, "n_resblocks": trunk_depth(sd),
                           "scale": _ups_scale(sd, n_feats)}
    if name == "propvsr":
        # fuser = [conv, ReLU, ResBlock * prop_blocks]
        cfg["prop_blocks"] = max(0, _max_index(sd, "fuse_fwd.", 1) - 2)
        cfg["causal_post"] = any(k.startswith("post_refine.") for k in sd)
        if cfg["causal_post"]:
            cfg["causal_post_blocks"] = _max_index(sd, "post_refine.body.", 2)
            in_w = sd.get("post_refine.in_conv.weight")
            if isinstance(in_w, torch.Tensor) and int(in_w.shape[1]) == n_feats * 3 + 1:
                cfg["causal_occlusion"] = True
        if any(k.startswith("flow.levels.") for k in sd):
            cfg["flow_type"] = "pyramid"
            cfg["flow_units"] = "pixels"
        else:
            # Checkpoints without arch.flow_units predate pixel-space LRFlow.
            cfg["flow_units"] = "normalized"
    else:
        cfg["temporal_mode"] = "offset_attn" if any(k.startswith("align.") for k in sd) else "stack_only"
        if any(k.startswith("align.levels.") for k in sd):
            cfg["align_type"] = "pyramid"
        if cfg["temporal_mode"] == "stack_only" and "reduce.weight" in sd:
            cfg["T"] = int(sd["reduce.weight"].shape[1]) // n_feats
    return cfg


def _from_train_config(obj, name: str) -> Dict[str, Any]:
    tc = obj.get("train_config") or obj.get("args") if isinstance(obj, dict) else None
    if not isinstance(tc, dict):
        return {}
    out = {}
    if name in ("vsrnet", "propvsr") and "T" in tc:
        out["T"] = int(tc["T"])
    if name == "vsrnet" and "hr_crop" in tc and "scale" in tc:
        out["lr_train_crop"] = int(tc["hr_crop"]) // int(tc["scale"])
    if name == "basicvsrpp":
        for k in ("scale", "mid_channels", "num_blocks", "feat_blocks", "reconstruction_blocks",
                  "deform_groups", "max_residue_magnitude", "propagation_mode"):
            if k in tc:
                out[k] = tc[k]
    return out


def build_vsr(cfg: Dict[str, Any]) -> torch.nn.Module:
    cls = ARCHS[cfg["name"]]
    params = inspect.signature(cls.__init__).parameters
    return cls(**{k: v for k, v in cfg.items() if k in params})


def resolve_config(obj, sd=None, overrides: Optional[Dict[str, Any]] = None,
                   fallbacks: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """``fallbacks`` only fill in what the checkpoint doesn't say; ``overrides`` always win."""
    sd = sd if sd is not None else extract_generator_state(obj)
    meta = arch_from_checkpoint(obj)
    name = meta.get("name") or detect_arch(sd)
    if name == "basicvsrpp" and "name" not in meta and meta:
        meta["name"] = name  # BasicVSR++ checkpoints predate the "name" field
    cfg = {"name": name}
    cfg.update({k: v for k, v in (fallbacks or {}).items() if v is not None})
    cfg.update(_from_train_config(obj, name))
    cfg.update(infer_config_from_state(sd) if not meta else {})
    if name == "propvsr" and "flow_units" not in meta and cfg.get("flow_type", "simple") != "pyramid":
        # Preserve legacy normalized flow convention for pre-fix checkpoints that
        # carry arch metadata but predate the flow_units field.
        cfg["flow_units"] = "normalized"
    cfg.update(meta)
    cfg.update({k: v for k, v in (overrides or {}).items() if v is not None})
    return cfg


def build_from_checkpoint(obj, overrides: Optional[Dict[str, Any]] = None,
                          fallbacks: Optional[Dict[str, Any]] = None) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Return ``(model_with_weights, config)``.

    Loading is strict except for modules that may legitimately be absent from
    older checkpoints: a freshly enabled causal refiner (zero-init identity) and
    the stack_only ``reduce`` conv (never saved before it became a real layer).
    """
    sd = extract_generator_state(obj, strip=("module.", "generator."))
    cfg = resolve_config(obj, sd, overrides, fallbacks)
    model = build_vsr(cfg)
    inc = model.load_state_dict(sd, strict=False)
    allowed_missing = ("post_refine.", "reduce.")
    bad_missing = [k for k in inc.missing_keys if not k.startswith(allowed_missing)]
    if cfg["name"] == "propvsr" and not cfg.get("causal_post"):
        ignorable = [k for k in inc.unexpected_keys if k.startswith("post_refine.")]
        if ignorable:
            print("[load] WARNING: checkpoint contains post_refine weights but causal_post is off; they are ignored.")
    else:
        ignorable = []
    bad_unexpected = [k for k in inc.unexpected_keys if k not in ignorable]
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            "VSR checkpoint does not match the model.\n"
            f"Missing: {bad_missing[:12]}\nUnexpected: {bad_unexpected[:12]}\nConfig: {cfg}"
        )
    if inc.missing_keys:
        print(f"[load] {len(inc.missing_keys)} tensors not in checkpoint (fresh init): "
              f"{sorted({k.split('.')[0] for k in inc.missing_keys})}")
    return model, cfg


__all__ = ["ARCHS", "VSRNet", "PropVSRNet", "BasicVSRPP", "BasicVSRPlusPlusRepo", "detect_arch",
           "infer_config_from_state", "resolve_config", "build_vsr", "build_from_checkpoint", "trunk_depth"]
