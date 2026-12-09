"""HR-only VSR datasets: LR clips are synthesized from HR clips on the fly.

Layout: ``<root>/<seq>/*.png`` (HR frames only; ``HR/`` for training, ``valHR/``
for validation).

Training (``HROnlyVSRSeqDataset``) returns exactly what ``PairedVSRSeqDataset``
returns, so the VSR trainers work unchanged:

    lr_frames, hr_frames   # lists of T + output_unroll - 1 tensors [3,h,w] / [3,H,W]

Per sample: one random crop + flip shared by every frame, then the LR window
comes from ``vsr.degradation.degrade_clip`` (a random preset from
``vsr/degradation/presets/training.py`` with parameters sampled once per clip,
including temporal ops like micro shimmer and MPEG-2), or a clean bicubic
downscale with probability ``1 - lr_degrade_prob``.
"""
import os
import random
from typing import List, Optional, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import to_tensor

from ...common.image_io import list_dirs, list_images
from ...sisr.data.transforms import _reflect_pad
from ..degradation import degrade_clip


def _bicubic(frames, size):
    return [f.resize(size, Image.BICUBIC) for f in frames]


def synthesize_lr(hr_frames: List[Image.Image], scale: int, *, degrade: bool, seed: Optional[int] = None,
                  preset_name: Optional[str] = None, pad_hr: int = 0) -> List[Image.Image]:
    """LR frames for an HR clip whose size is divisible by ``scale``.

    ``pad_hr`` reflect-pads the HR clip before degrading and crops the LR back
    afterwards, so kernels (blur, echo, emboss, MPEG-2 blocks) don't see a hard
    border.
    """
    w, h = hr_frames[0].size
    lr_size = (w // scale, h // scale)
    if not degrade:
        return _bicubic(hr_frames, lr_size)
    pad_lr = max(0, int(pad_hr)) // scale
    if pad_lr == 0:
        return degrade_clip(hr_frames, lr_size, seed=seed, preset_name=preset_name)
    padded = [_reflect_pad(f, pad_lr * scale) for f in hr_frames]
    lr = degrade_clip(padded, (lr_size[0] + 2 * pad_lr, lr_size[1] + 2 * pad_lr), seed=seed, preset_name=preset_name)
    return [f.crop((pad_lr, pad_lr, pad_lr + lr_size[0], pad_lr + lr_size[1])) for f in lr]


def _scan(root: str, min_len: int) -> List[Tuple[str, List[str]]]:
    seqs = []
    for sd in list_dirs(root):
        frames = list_images(sd)
        if len(frames) >= min_len:
            seqs.append((os.path.basename(sd), frames))
    return seqs


class HROnlyVSRSeqDataset(Dataset):
    def __init__(self, hr_root: str, scale: int = 2, hr_crop: int = 128, T: int = 5, output_unroll: int = 1,
                 color_aug: bool = False, hflip_prob: float = 0.5, lr_degrade_prob: float = 1.0,
                 degrade_pad_hr: int = 0, preset_name: Optional[str] = None,
                 deterministic_seed: Optional[int] = None):
        super().__init__()
        assert T % 2 == 1, "T must be odd"
        if hr_crop % scale:
            raise ValueError(f"hr_crop={hr_crop} must be divisible by scale={scale}")
        if output_unroll < 1:
            raise ValueError("output_unroll must be >= 1")
        self.scale, self.hr_crop, self.T = int(scale), int(hr_crop), int(T)
        self.sample_len = self.T + int(output_unroll) - 1
        self.color_aug, self.hflip_prob = bool(color_aug), float(hflip_prob)
        self.lr_degrade_prob, self.degrade_pad_hr = float(lr_degrade_prob), int(degrade_pad_hr)
        self.preset_name, self.det_seed = preset_name, deterministic_seed
        self.seqs = _scan(hr_root, self.sample_len)
        if not self.seqs:
            raise FileNotFoundError(f"No HR sequences with >= {self.sample_len} frames under {hr_root}")
        self.index = [(si, start) for si, (_, frames) in enumerate(self.seqs)
                      for start in range(len(frames) - self.sample_len + 1)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        rng = random.Random(self.det_seed + idx) if self.det_seed is not None else random
        si, start = self.index[idx]
        paths = self.seqs[si][1][start:start + self.sample_len]
        hr = [Image.open(p).convert("RGB") for p in paths]

        w, h = hr[0].size
        c = self.hr_crop
        if w < c or h < c:
            raise ValueError(f"{self.seqs[si][0]}: frames {w}x{h} are smaller than hr_crop={c}")
        x, y = rng.randint(0, w - c), rng.randint(0, h - c)
        hr = [f.crop((x, y, x + c, y + c)) for f in hr]
        if rng.random() < self.hflip_prob:
            hr = [f.transpose(Image.FLIP_LEFT_RIGHT) for f in hr]

        degrade = rng.random() < self.lr_degrade_prob
        seed = (self.det_seed + idx) if self.det_seed is not None else None
        lr = synthesize_lr(hr, self.scale, degrade=degrade, seed=seed, preset_name=self.preset_name,
                           pad_hr=self.degrade_pad_hr)

        if self.color_aug:  # same brightness/contrast change on LR and HR, as in PairedVSRSeqDataset
            b, k = 1.0 + (rng.random() * 0.2 - 0.1), 1.0 + (rng.random() * 0.2 - 0.1)
            lr = [TF.adjust_contrast(TF.adjust_brightness(f, b), k) for f in lr]
            hr = [TF.adjust_contrast(TF.adjust_brightness(f, b), k) for f in hr]
        return [to_tensor(f) for f in lr], [to_tensor(f) for f in hr]


class HROnlyVSRValDataset(Dataset):
    """Whole validation sequences with LR synthesized deterministically (clean or degraded).

    Returns ``(lr_frames, hr_frames, seq_name, frame_indices)`` like ``ValVSRSequenceLoader``.
    With ``val_crop`` the HR frames are center-cropped *before* degrading (cheaper,
    and the trainer's own val crop then becomes a no-op).
    """

    def __init__(self, hr_root: str, scale: int = 2, seq_len: Optional[int] = None, val_crop: int = 0,
                 degrade: bool = False, seed: int = 1234, preset_name: Optional[str] = None, degrade_pad_hr: int = 0):
        super().__init__()
        self.scale, self.seq_len, self.val_crop = int(scale), seq_len, int(val_crop or 0)
        self.degrade, self.seed, self.preset_name, self.pad = bool(degrade), int(seed), preset_name, int(degrade_pad_hr)
        self.seqs = _scan(hr_root, 1)
        if not self.seqs:
            raise FileNotFoundError(f"No HR sequences under {hr_root}")

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        name, paths = self.seqs[idx]
        if self.seq_len is not None:
            paths = paths[:self.seq_len]
        hr = [Image.open(p).convert("RGB") for p in paths]
        w, h = hr[0].size
        s = self.scale
        cw = min(self.val_crop or w, w) // s * s
        ch = min(self.val_crop or h, h) // s * s
        x, y = (w - cw) // 2, (h - ch) // 2
        hr = [f.crop((x, y, x + cw, y + ch)) for f in hr]
        lr = synthesize_lr(hr, s, degrade=self.degrade, seed=self.seed + idx, preset_name=self.preset_name, pad_hr=self.pad)
        return [to_tensor(f) for f in lr], [to_tensor(f) for f in hr], name, list(range(len(hr)))


class HROnlyBasicVSRPPClipDataset(Dataset):
    """HR-only clip dataset for BasicVSR++, returning stacked [T,3,h,w] / [T,3,H,W]."""

    def __init__(
        self,
        hr_root: str,
        *,
        scale: int = 2,
        hr_crop: int = 256,
        num_frames: int = 12,
        interval: int = 1,
        hflip: bool = True,
        vflip: bool = True,
        transpose: bool = True,
        temporal_reverse: bool = True,
        lr_degrade_prob: float = 1.0,
        degrade_pad_hr: int = 0,
        preset_name: Optional[str] = None,
        deterministic_seed: Optional[int] = None,
    ):
        super().__init__()
        if num_frames < 3:
            raise ValueError("num_frames must be >= 3 for second-order propagation")
        if hr_crop % scale != 0:
            raise ValueError(f"hr_crop={hr_crop} must be divisible by scale={scale}")
        self.scale = int(scale)
        self.hr_crop = int(hr_crop)
        self.num_frames = int(num_frames)
        self.interval = int(interval)
        self.hflip = bool(hflip)
        self.vflip = bool(vflip)
        self.transpose = bool(transpose)
        self.temporal_reverse = bool(temporal_reverse)
        self.lr_degrade_prob = float(lr_degrade_prob)
        self.degrade_pad_hr = int(degrade_pad_hr)
        self.preset_name = preset_name
        self.det_seed = deterministic_seed

        span = (self.num_frames - 1) * self.interval + 1
        self.seqs = _scan(hr_root, span)
        if not self.seqs:
            raise FileNotFoundError(f"No HR sequences with >= {span} frames under {hr_root}")
        self.index = [
            (si, start)
            for si, (_, frames) in enumerate(self.seqs)
            for start in range(len(frames) - span + 1)
        ]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int):
        rng = random.Random(self.det_seed + idx) if self.det_seed is not None else random
        si, start = self.index[idx]
        name, paths = self.seqs[si]
        ids = [start + i * self.interval for i in range(self.num_frames)]
        hr_imgs = [Image.open(paths[i]).convert("RGB") for i in ids]

        w, h = hr_imgs[0].size
        c = self.hr_crop
        if w < c or h < c:
            raise RuntimeError(f"{name}: HR frame {w}x{h} smaller than hr_crop={c}")
        x, y = rng.randint(0, w - c), rng.randint(0, h - c)
        hr_imgs = [im.crop((x, y, x + c, y + c)) for im in hr_imgs]

        degrade = rng.random() < self.lr_degrade_prob
        seed = (self.det_seed + idx) if self.det_seed is not None else None
        lr_imgs = synthesize_lr(
            hr_imgs,
            self.scale,
            degrade=degrade,
            seed=seed,
            preset_name=self.preset_name,
            pad_hr=self.degrade_pad_hr,
        )

        lr = torch.stack([to_tensor(im) for im in lr_imgs], dim=0)
        hr = torch.stack([to_tensor(im) for im in hr_imgs], dim=0)
        if self.hflip and rng.random() < 0.5:
            lr, hr = torch.flip(lr, dims=(-1,)), torch.flip(hr, dims=(-1,))
        if self.vflip and rng.random() < 0.5:
            lr, hr = torch.flip(lr, dims=(-2,)), torch.flip(hr, dims=(-2,))
        if self.transpose and rng.random() < 0.5:
            lr, hr = lr.transpose(-2, -1).contiguous(), hr.transpose(-2, -1).contiguous()
        if self.temporal_reverse and rng.random() < 0.5:
            lr, hr = torch.flip(lr, dims=(0,)), torch.flip(hr, dims=(0,))
        return lr.contiguous(), hr.contiguous(), name, start


class HROnlyBasicVSRPPValDataset(Dataset):
    """Whole HR-only validation sequences returning stacked [T,3,h,w] / [T,3,H,W] for BasicVSR++."""

    def __init__(
        self,
        hr_root: str,
        *,
        scale: int = 2,
        seq_len: Optional[int] = None,
        val_crop: int = 0,
        degrade: bool = False,
        seed: int = 1234,
        preset_name: Optional[str] = None,
        degrade_pad_hr: int = 0,
    ):
        super().__init__()
        self.scale = int(scale)
        self.seq_len = seq_len
        self.val_crop = int(val_crop or 0)
        self.degrade = bool(degrade)
        self.seed = int(seed)
        self.preset_name = preset_name
        self.pad = int(degrade_pad_hr)
        self.seqs = _scan(hr_root, 3)
        if not self.seqs:
            raise FileNotFoundError(f"No HR sequences with >= 3 frames under {hr_root}")

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int):
        name, paths = self.seqs[idx]
        if self.seq_len is not None:
            paths = paths[:self.seq_len]
        hr_imgs = [Image.open(p).convert("RGB") for p in paths]
        w, h = hr_imgs[0].size
        s = self.scale
        cw = min(self.val_crop or w, w) // s * s
        ch = min(self.val_crop or h, h) // s * s
        x, y = (w - cw) // 2, (h - ch) // 2
        hr_imgs = [im.crop((x, y, x + cw, y + ch)) for im in hr_imgs]
        lr_imgs = synthesize_lr(
            hr_imgs,
            s,
            degrade=self.degrade,
            seed=self.seed + idx,
            preset_name=self.preset_name,
            pad_hr=self.pad,
        )
        lr = torch.stack([to_tensor(im) for im in lr_imgs], dim=0)
        hr = torch.stack([to_tensor(im) for im in hr_imgs], dim=0)
        return lr, hr, name
