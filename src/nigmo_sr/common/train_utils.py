"""Small helpers shared by the training loops."""
import copy
import random

import numpy as np
import torch


class ModelEMA:
    """Exponential Moving Average shadow copy of a generator for stable eval/inference.

    Stores plain ``state_dict`` weights so checkpoints remain backwards-compatible
    and EMA weights can be exported directly as a standalone generator.
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.999, warmup: bool = True):
        if not (0.0 < decay < 1.0):
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}")
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.num_updates = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def sync_from(self, model: torch.nn.Module):
        """Copy live model weights into the EMA shadow copy (e.g. after loading pretrained/resume)."""
        self.module.load_state_dict(model.state_dict(), strict=True)

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        self.num_updates += 1
        d = self.decay
        if self.warmup:
            d = min(d, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        ema_sd = self.module.state_dict()
        src_sd = model.state_dict()
        for k, v_ema in ema_sd.items():
            v_src = src_sd[k].detach()
            if v_ema.is_floating_point():
                v_ema.mul_(d).add_(v_src.to(device=v_ema.device, dtype=v_ema.dtype), alpha=1.0 - d)
            else:
                v_ema.copy_(v_src.to(device=v_ema.device))

    def state_dict(self) -> dict:
        return self.module.state_dict()

    def load_state_dict(self, sd: dict, strict: bool = True):
        return self.module.load_state_dict(sd, strict=strict)


def ramp(weight, step, warmup):
    """Linear warm-up of a loss weight over ``warmup`` steps."""
    if warmup <= 0:
        return weight
    return weight * min(1.0, step / float(warmup))


def set_requires_grad(model, flag: bool):
    for p in model.parameters():
        p.requires_grad_(flag)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device_auto() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
