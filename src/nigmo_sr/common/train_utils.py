"""Small helpers shared by the training loops."""
import random

import numpy as np
import torch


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
