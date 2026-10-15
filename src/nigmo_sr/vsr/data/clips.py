"""Paired sequence datasets for the standalone BasicVSR++ trainer."""

from __future__ import annotations

import glob
import os
import random
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor


IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")


def _list_images(path: str) -> List[str]:
    return sorted(
        p for p in glob.glob(os.path.join(path, "*"))
        if os.path.isfile(p) and p.lower().endswith(IMG_EXTS)
    )


def _list_dirs(path: str) -> List[str]:
    return sorted(p for p in glob.glob(os.path.join(path, "*")) if os.path.isdir(p))


def _by_stem(paths: List[str]) -> Dict[str, str]:
    return {os.path.splitext(os.path.basename(p))[0]: p for p in paths}


class BasicVSRPPClipDataset(Dataset):
    """Paired random-crop clips.

    One index is one valid contiguous temporal clip. Spatial crop and augmentation
    are re-randomized every time the index is visited.
    """

    def __init__(
        self,
        lr_root: str,
        hr_root: str,
        *,
        scale: int = 2,
        hr_crop: int = 256,
        num_frames: int = 30,
        interval: int = 1,
        hflip: bool = True,
        vflip: bool = True,
        transpose: bool = True,
        temporal_reverse: bool = True,
    ):
        super().__init__()
        if num_frames < 3:
            raise ValueError("num_frames must be >=3 for second-order propagation")
        if hr_crop % scale != 0:
            raise ValueError(f"hr_crop={hr_crop} must be divisible by scale={scale}")
        self.lr_root = lr_root
        self.hr_root = hr_root
        self.scale = int(scale)
        self.hr_crop = int(hr_crop)
        self.num_frames = int(num_frames)
        self.interval = int(interval)
        self.hflip = bool(hflip)
        self.vflip = bool(vflip)
        self.transpose = bool(transpose)
        self.temporal_reverse = bool(temporal_reverse)

        self.seqs: List[Tuple[str, List[str], List[str]]] = []
        self.index: List[Tuple[int, int]] = []
        span = (self.num_frames - 1) * self.interval + 1

        for sd in _list_dirs(lr_root):
            name = os.path.basename(sd)
            lr_map = _by_stem(_list_images(sd))
            hr_map = _by_stem(_list_images(os.path.join(hr_root, name)))
            stems = sorted(set(lr_map) & set(hr_map))
            if len(stems) < span:
                continue
            lr = [lr_map[s] for s in stems]
            hr = [hr_map[s] for s in stems]
            seq_idx = len(self.seqs)
            self.seqs.append((name, lr, hr))
            for start in range(0, len(stems) - span + 1):
                self.index.append((seq_idx, start))

        if not self.index:
            raise RuntimeError(
                f"No valid clips found under {lr_root}; need at least {span} matched frames per sequence."
            )

    def __len__(self) -> int:
        return len(self.index)

    def _load(self, path: str) -> Image.Image:
        return Image.open(path).convert("RGB")

    def __getitem__(self, idx: int):
        seq_i, start = self.index[idx]
        name, lr_paths, hr_paths = self.seqs[seq_i]
        ids = [start + i * self.interval for i in range(self.num_frames)]

        lr_imgs = [self._load(lr_paths[i]) for i in ids]
        hr_imgs = [self._load(hr_paths[i]) for i in ids]

        lr_crop = self.hr_crop // self.scale
        lr_w, lr_h = lr_imgs[0].size
        hr_w, hr_h = hr_imgs[0].size
        if lr_w < lr_crop or lr_h < lr_crop:
            raise RuntimeError(
                f"LR frame {lr_w}x{lr_h} smaller than requested crop {lr_crop}x{lr_crop}"
            )
        if hr_w < self.hr_crop or hr_h < self.hr_crop:
            raise RuntimeError(
                f"HR frame {hr_w}x{hr_h} smaller than requested crop {self.hr_crop}x{self.hr_crop}"
            )

        x = random.randint(0, lr_w - lr_crop)
        y = random.randint(0, lr_h - lr_crop)
        lr_box = (x, y, x + lr_crop, y + lr_crop)
        hr_box = (
            x * self.scale,
            y * self.scale,
            x * self.scale + self.hr_crop,
            y * self.scale + self.hr_crop,
        )
        lr = torch.stack([to_tensor(im.crop(lr_box)) for im in lr_imgs], dim=0)
        hr = torch.stack([to_tensor(im.crop(hr_box)) for im in hr_imgs], dim=0)

        # BasicVSR-family training commonly uses paired spatial flips/transposes.
        if self.hflip and random.random() < 0.5:
            lr = torch.flip(lr, dims=(-1,))
            hr = torch.flip(hr, dims=(-1,))
        if self.vflip and random.random() < 0.5:
            lr = torch.flip(lr, dims=(-2,))
            hr = torch.flip(hr, dims=(-2,))
        if self.transpose and random.random() < 0.5:
            lr = lr.transpose(-2, -1).contiguous()
            hr = hr.transpose(-2, -1).contiguous()
        if self.temporal_reverse and random.random() < 0.5:
            lr = torch.flip(lr, dims=(0,))
            hr = torch.flip(hr, dims=(0,))

        return lr.contiguous(), hr.contiguous(), name, start


class BasicVSRPPValDataset(Dataset):
    def __init__(
        self,
        lr_root: str,
        hr_root: str,
        *,
        seq_len: Optional[int] = None,
    ):
        super().__init__()
        self.items = []
        for sd in _list_dirs(lr_root):
            name = os.path.basename(sd)
            lr_map = _by_stem(_list_images(sd))
            hr_map = _by_stem(_list_images(os.path.join(hr_root, name)))
            stems = sorted(set(lr_map) & set(hr_map))
            if seq_len is not None:
                stems = stems[:seq_len]
            if len(stems) >= 3:
                self.items.append((name, [lr_map[s] for s in stems], [hr_map[s] for s in stems]))
        if not self.items:
            raise RuntimeError(f"No validation sequences found under {lr_root}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        name, lr_paths, hr_paths = self.items[idx]
        lr = torch.stack([to_tensor(Image.open(p).convert("RGB")) for p in lr_paths], dim=0)
        hr = torch.stack([to_tensor(Image.open(p).convert("RGB")) for p in hr_paths], dim=0)
        return lr, hr, name
