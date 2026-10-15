"""HR-only VSR datasets (LR synthesized by the video degradation presets)."""
import numpy as np
import pytest
import torch
from PIL import Image

from nigmo_sr.vsr.data import HROnlyVSRSeqDataset, HROnlyVSRValDataset
from nigmo_sr.vsr.data.hr_only import synthesize_lr
from nigmo_sr.vsr.degradation import load_training_presets


def _write_seqs(root, n_seq=2, n_frames=8, w=96, h=80, static=False):
    rng = np.random.RandomState(0)
    for s in range(n_seq):
        big = Image.fromarray(rng.randint(0, 256, (h // 4 + 8, w // 4 + 8, 3)).astype(np.uint8)).resize((w + 32, h + 32), Image.BICUBIC)
        (root / f"seq{s}").mkdir(parents=True)
        for f in range(n_frames):
            o = 0 if static else 2 * f
            big.crop((o, o // 2, o + w, o // 2 + h)).save(root / f"seq{s}" / f"{f:05d}.png")
    return root


@pytest.fixture
def hr_root(tmp_path):
    return _write_seqs(tmp_path / "HR")


@pytest.mark.parametrize("scale,T,unroll", [(2, 3, 1), (2, 5, 3), (4, 3, 1)])
def test_shapes(hr_root, scale, T, unroll):
    ds = HROnlyVSRSeqDataset(str(hr_root), scale=scale, hr_crop=64, T=T, output_unroll=unroll, deterministic_seed=0)
    n = T + unroll - 1
    assert len(ds) == 2 * (8 - n + 1)
    lr, hr = ds[0]
    assert len(lr) == len(hr) == n
    assert tuple(lr[0].shape) == (3, 64 // scale, 64 // scale) and tuple(hr[0].shape) == (3, 64, 64)
    assert lr[0].dtype == torch.float32 and 0 <= float(lr[0].min()) and float(lr[0].max()) <= 1


def test_deterministic_with_seed(hr_root):
    ds = HROnlyVSRSeqDataset(str(hr_root), scale=2, hr_crop=48, T=3, deterministic_seed=7)
    a, b = ds[2], ds[2]
    assert all(torch.equal(x, y) for x, y in zip(a[0] + a[1], b[0] + b[1]))
    c = ds[3]
    assert not torch.equal(a[0][0], c[0][0])


def test_same_crop_and_flip_on_every_frame(tmp_path):
    root = _write_seqs(tmp_path / "HR", n_seq=1, static=True)
    ds = HROnlyVSRSeqDataset(str(root), scale=2, hr_crop=48, T=5, lr_degrade_prob=0.0, hflip_prob=0.5)
    for _ in range(6):
        lr, hr = ds[0]
        assert all(torch.equal(hr[0], f) for f in hr[1:]) and all(torch.equal(lr[0], f) for f in lr[1:])


def test_clean_path_is_bicubic(hr_root):
    ds = HROnlyVSRSeqDataset(str(hr_root), scale=2, hr_crop=48, T=3, lr_degrade_prob=0.0, hflip_prob=0.0,
                             deterministic_seed=1)
    lr, hr = ds[0]
    from torchvision.transforms.functional import to_pil_image, to_tensor
    for l, h in zip(lr, hr):
        assert torch.equal(l, to_tensor(to_pil_image(h).resize((24, 24), Image.BICUBIC)))


def test_degraded_path_and_named_preset(hr_root):
    name = sorted(load_training_presets())[0]
    kw = dict(scale=2, hr_crop=64, T=3, hflip_prob=0.0, deterministic_seed=3)
    clean = HROnlyVSRSeqDataset(str(hr_root), lr_degrade_prob=0.0, **kw)[1][0]
    deg = HROnlyVSRSeqDataset(str(hr_root), lr_degrade_prob=1.0, preset_name=name, degrade_pad_hr=8, **kw)[1][0]
    assert tuple(deg[0].shape) == (3, 32, 32)
    assert not torch.equal(clean[0], deg[0])


@pytest.mark.parametrize("preset", sorted(load_training_presets()))
def test_synthesize_lr_with_padding(preset):
    rng = np.random.RandomState(0)
    hr = [Image.fromarray(rng.randint(0, 256, (64, 64, 3)).astype(np.uint8)) for _ in range(4)]
    for pad in (0, 9):
        lr = synthesize_lr(hr, 2, degrade=True, seed=5, preset_name=preset, pad_hr=pad)
        assert len(lr) == 4 and all(f.size == (32, 32) for f in lr)


def test_val_dataset(hr_root):
    clean = HROnlyVSRValDataset(str(hr_root), scale=2, seq_len=5, val_crop=48, degrade=False)
    deg = HROnlyVSRValDataset(str(hr_root), scale=2, seq_len=5, val_crop=48, degrade=True, seed=11)
    lr, hr, name, idx = clean[0]
    assert name == "seq0" and idx == list(range(5)) and tuple(hr[0].shape) == (3, 48, 48) and tuple(lr[0].shape) == (3, 24, 24)
    d1, d2 = deg[0][0], deg[0][0]
    assert all(torch.equal(a, b) for a, b in zip(d1, d2)) and not torch.equal(d1[0], lr[0])
    full = HROnlyVSRValDataset(str(hr_root), scale=4, val_crop=0)[1]
    assert tuple(full[1][0].shape) == (3, 80, 96) and tuple(full[0][0].shape) == (3, 20, 24)


def test_trainer_rejects_unknown_preset():
    from nigmo_sr.common.config import parse_with_config
    from nigmo_sr.vsr.train.args import build_gan_parser, validate_gan_args
    ap = build_gan_parser()
    args = parse_with_config(ap, ["--dataset", "d", "--hr_only", "--degrade_preset", "nope"])
    with pytest.raises(SystemExit):
        validate_gan_args(ap, args)
