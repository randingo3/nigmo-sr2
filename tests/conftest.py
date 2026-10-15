import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

from helpers import FixtureStore  # noqa: E402

_stores = {}


@pytest.fixture
def fixture_store(request):
    """One JSON fixture file per test module (tests/fixtures/<module>.json)."""
    name = Path(request.node.fspath).stem.replace("test_", "")
    if name not in _stores:
        _stores[name] = FixtureStore(name)
    return _stores[name]


def pytest_sessionfinish(session, exitstatus):
    for store in _stores.values():
        store.save()


def _write_img(path, w, h, seed):
    rng = np.random.RandomState(seed)
    # smooth-ish content so resampling/filters have structure to act on
    base = rng.randint(0, 256, size=(h // 4 + 1, w // 4 + 1, 3)).astype(np.uint8)
    img = Image.fromarray(base).resize((w, h), Image.BICUBIC)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return img


@pytest.fixture(scope="session")
def data_root(tmp_path_factory):
    """Tiny deterministic dataset in the repo's expected layout.

    SISR: HR/, LR/ (x2), valHR/, valLR/ with flat images.
    VSR:  vHR/<seq>/*.png, vLR/<seq>/*.png (x2), 2 sequences x 6 frames.
    """
    root = tmp_path_factory.mktemp("data")
    (root / "LR").mkdir(parents=True)
    for i in range(4):
        hr = _write_img(root / "HR" / f"img{i:02d}.png", 64, 64, i)
        hr.resize((32, 32), Image.BICUBIC).save(root / "LR" / f"img{i:02d}.png")
    for s in range(2):
        for f in range(6):
            hr = _write_img(root / "vHR" / f"seq{s}" / f"{f:05d}.png", 64, 64, 100 + s * 10 + f)
            (root / "vLR" / f"seq{s}").mkdir(parents=True, exist_ok=True)
            hr.resize((32, 32), Image.BICUBIC).save(root / "vLR" / f"seq{s}" / f"{f:05d}.png")
    return root
