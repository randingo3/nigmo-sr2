"""Shared helpers for the regression suite.

The suite pins *behaviour*, not implementation: model weights are filled
deterministically from each parameter's name (so construction order doesn't
matter), and outputs are reduced to summary statistics that are compared with a
tolerance against JSON fixtures captured from the pre-refactor code.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import zlib
from pathlib import Path

import numpy as np
import torch

FIXTURES = Path(__file__).parent / "fixtures"
REGEN = os.environ.get("NIGMO_REGEN") == "1"


def seed_all(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def seeded_fill(module: torch.nn.Module):
    """Overwrite every parameter with values derived from its name only."""
    for name, p in sorted(module.named_parameters(), key=lambda kv: kv[0]):
        g = torch.Generator().manual_seed(zlib.crc32(name.encode()))
        if p.dim() >= 2:
            fan_in = max(1, p[0].numel())
            v = torch.randn(p.shape, generator=g) / math.sqrt(fan_in)
        else:
            v = torch.randn(p.shape, generator=g) * 0.02
        p.copy_(v.to(p.dtype))
    return module


def state_signature(module: torch.nn.Module) -> dict:
    return {k: list(v.shape) for k, v in module.state_dict().items()}


def tensor_stats(t) -> dict:
    if isinstance(t, (list, tuple)):
        t = torch.stack([x.detach().float().cpu() for x in t])
    t = torch.as_tensor(t).detach().double().cpu()
    flat = t.flatten()
    n = flat.numel()
    idx = torch.linspace(0, n - 1, steps=min(32, n)).long() if n else torch.zeros(0, dtype=torch.long)
    return {
        "shape": list(t.shape),
        "sum": float(flat.sum()),
        "mean": float(flat.mean()) if n else 0.0,
        "std": float(flat.std()) if n > 1 else 0.0,
        "absmean": float(flat.abs().mean()) if n else 0.0,
        "samples": [float(x) for x in flat[idx]],
    }


def image_md5(img) -> str:
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return hashlib.md5(arr.tobytes()).hexdigest() + f":{arr.shape[1]}x{arr.shape[0]}"


def _close(a, b, path, rtol, atol, errors):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            errors.append(f"{path}: keys differ: only-new={sorted(set(a) - set(b))[:8]} only-fixture={sorted(set(b) - set(a))[:8]}")
            return
        for k in a:
            _close(a[k], b[k], f"{path}.{k}", rtol, atol, errors)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            errors.append(f"{path}: length {len(a)} != {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{path}[{i}]", rtol, atol, errors)
    elif isinstance(a, float) or isinstance(b, float):
        if not math.isclose(float(a), float(b), rel_tol=rtol, abs_tol=atol):
            errors.append(f"{path}: {a!r} != {b!r}")
    elif a != b:
        errors.append(f"{path}: {a!r} != {b!r}")


class FixtureStore:
    """Load/compare (or, with NIGMO_REGEN=1, record) values for one fixture file."""

    def __init__(self, name: str):
        self.path = FIXTURES / f"{name}.json"
        self.data = {}
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
        self.dirty = False

    def check(self, key: str, value, rtol: float = 1e-4, atol: float = 1e-6):
        value = json.loads(json.dumps(value))  # normalise tuples -> lists, etc.
        if REGEN:
            self.data[key] = value
            self.dirty = True
            return
        assert key in self.data, f"no fixture for {key!r} in {self.path.name}; run with NIGMO_REGEN=1 against the reference code"
        errors = []
        _close(value, self.data[key], key, rtol, atol, errors)
        assert not errors, "\n".join(errors[:20])

    def save(self):
        if self.dirty:
            FIXTURES.mkdir(exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=1, sort_keys=True))
