"""Dataset outputs on a tiny generated dataset, with all RNGs seeded."""
import torch

import impl
from helpers import seed_all, tensor_stats


def _items(ds, idxs=(0, 1)):
    out = []
    for i in idxs:
        seed_all(100 + i)
        item = ds[i]
        out.append(item)
    return out


def _stats_tree(x):
    if torch.is_tensor(x):
        return tensor_stats(x)
    if isinstance(x, (list, tuple)):
        if x and all(torch.is_tensor(t) and t.shape == x[0].shape for t in x):
            return tensor_stats(torch.stack(list(x)))
        return [_stats_tree(t) for t in x]
    return x


def test_paired_sisr(data_root, fixture_store):
    ds = impl.paired_sisr_ds(hr_dir=str(data_root / "HR"), lr_dir=str(data_root / "LR"), hr_crop_size=32, scale=2,
                             crop_mode="random", hflip_prob=0.5, vflip_prob=0.5, rot90_prob=0.5,
                             color_jitter_prob=0.5, blur_prob=0.5)
    assert len(ds) == 4
    fixture_store.check("paired", _stats_tree(_items(ds)))


def test_paired_sisr_no_lr(data_root, fixture_store):
    ds = impl.paired_sisr_ds(hr_dir=str(data_root / "HR"), hr_crop_size=32, scale=2, crop_mode="center")
    fixture_store.check("paired_no_lr", _stats_tree(_items(ds)))


def test_hr_only_sisr(data_root, fixture_store):
    ds = impl.hr_only_sisr_ds(hr_dir=str(data_root / "HR"), hr_crop_size=32, scale=2, crop_mode="random",
                              hflip_prob=0.5, color_jitter_prob=0.5, lr_degrade_prob=1.0, degrade_pad_hr=4)
    fixture_store.check("hr_only", _stats_tree(_items(ds)))
    val = impl.hr_only_sisr_ds(hr_dir=str(data_root / "HR"), hr_crop_size=32, scale=2, crop_mode="center",
                               hflip_prob=0.0, color_jitter_prob=0.0, lr_degrade_prob=1.0,
                               deterministic_degrade_seed=1234, degrade_pad_hr=4)
    fixture_store.check("hr_only_val", _stats_tree(_items(val)))


def test_synthetic_sisr(data_root, fixture_store):
    ds = impl.synthetic_sisr_ds(hr_dir=str(data_root / "HR"), hr_crop_size=32, scale=2, crop_mode="random",
                                add_blur_prob=0.5, add_noise_prob=0.5)
    fixture_store.check("synthetic", _stats_tree(_items(ds)))


def test_vsr_window(data_root, fixture_store):
    ds = impl.vsr_window_ds(str(data_root / "vLR"), str(data_root / "vHR"), scale=2, hr_crop=32, T=3, color_aug=True, output_unroll=2)
    fixture_store.check("window_len", len(ds))
    fixture_store.check("window", _stats_tree(_items(ds)))
    val = impl.vsr_window_val_ds(str(data_root / "vLR"), str(data_root / "vHR"), scale=2, seq_len=4)
    lr, hr, name, idx = val[1]
    fixture_store.check("window_val", {"lr": _stats_tree(lr), "hr": _stats_tree(hr), "name": name, "idx": idx})


def test_vsr_clip(data_root, fixture_store):
    ds = impl.vsr_clip_ds(str(data_root / "vLR"), str(data_root / "vHR"), scale=2, hr_crop=32, num_frames=3)
    fixture_store.check("clip_len", len(ds))
    fixture_store.check("clip", _stats_tree(_items(ds)))
    val = impl.vsr_clip_val_ds(str(data_root / "vLR"), str(data_root / "vHR"), seq_len=4)
    fixture_store.check("clip_val", _stats_tree(list(val[0])))
