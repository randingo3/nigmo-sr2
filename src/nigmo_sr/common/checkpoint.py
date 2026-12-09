"""Checkpoint reading/writing shared by every trainer and inference tool.

Formats found in the wild (all still load):

* ``{"G": sd, "D": ..., "opt_G": ...}``   GAN trainers (full / resume checkpoints)
* ``{"model": sd, ...}``                  train_sisr.py, vsr_G_final.pt, BasicVSR++
* ``{"generator"|"state_dict": sd}``      third-party / MMagic-style
* raw ``sd``                              ``*_last_G.pt`` and extracted generators

New generator files are written as ``{"G": sd, "arch": {...}, "format": 2}`` so
inference can rebuild the model without matching CLI flags.
"""
from __future__ import annotations

import os
import shutil
from datetime import datetime
from typing import Dict, Optional

import torch

FORMAT_VERSION = 2
_GENERATOR_KEYS = ("G", "model", "generator", "state_dict")


def strip_prefixes(sd: Dict[str, torch.Tensor], prefixes=("module.",)) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        for p in prefixes:
            if k.startswith(p):
                k = k[len(p):]
        out[k] = v
    return out


def extract_generator_state(obj, *, strip=("module.",), prefer_ema: bool = False) -> Dict[str, torch.Tensor]:
    """Return the generator state dict from any checkpoint format the repo uses."""
    state = None
    keys = ("G_ema",) + _GENERATOR_KEYS if prefer_ema else _GENERATOR_KEYS
    if isinstance(obj, dict):
        for key in keys:
            value = obj.get(key)
            if isinstance(value, dict):
                state = value
                break
        if state is None and obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
            state = obj
    if state is None:
        raise ValueError("Could not find generator weights in checkpoint")
    state = {k: v for k, v in state.items() if isinstance(v, torch.Tensor)}
    return strip_prefixes(state, strip)


def load_checkpoint(path: str, map_location="cpu"):
    return torch.load(path, map_location=map_location)


def arch_from_checkpoint(obj) -> dict:
    if isinstance(obj, dict) and isinstance(obj.get("arch"), dict):
        return dict(obj["arch"])
    return {}


def save_ckpt(state: dict, path: str):
    """Atomic save: a crash or Colab disconnect mid-write can't corrupt ``path``."""
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def generator_payload(G: torch.nn.Module, **extra) -> dict:
    """``{"G": sd, "arch": cfg, "format": 2}`` for any model with ``arch_config()``."""
    payload = {"G": G.state_dict(), "format": FORMAT_VERSION}
    if hasattr(G, "arch_config"):
        payload["arch"] = G.arch_config()
    payload.update(extra)
    return payload


def save_generator(G: torch.nn.Module, path: str, **extra):
    save_ckpt(generator_payload(G, **extra), path)


def load_generator_weights(model: torch.nn.Module, path_or_obj, *, strict: bool = True, map_location="cpu"):
    obj = load_checkpoint(path_or_obj, map_location) if isinstance(path_or_obj, str) else path_or_obj
    return model.load_state_dict(extract_generator_state(obj), strict=strict)


def prepare_exp_dir(exp_dir: str, *, resume: Optional[str] = None) -> str:
    """Create ``exp_dir``; if it already exists and we are *not* resuming, move
    the old one aside to ``<exp_dir>_archived_<timestamp>`` first."""
    if os.path.isdir(exp_dir) and not resume:
        print(exp_dir + " detected as existing folder")
        archived = f"{exp_dir}_archived_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        shutil.move(exp_dir, archived)
        print(exp_dir + " has been renamed to " + archived)
    os.makedirs(exp_dir, exist_ok=True)
    return exp_dir
