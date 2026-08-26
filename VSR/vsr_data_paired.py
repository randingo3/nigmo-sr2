# vsr_data_paired.py (augmented with sequence dataset)
import os, glob, random
from typing import Optional, Tuple, Dict, List
from PIL import Image
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import to_tensor

def list_images(d):
    exts = ('.png','.jpg','.jpeg','.bmp','.webp')
    return sorted([p for p in glob.glob(os.path.join(d, '*')) if p.lower().endswith(exts)])

def list_seq_dirs(root):
    return sorted([p for p in glob.glob(os.path.join(root, '*')) if os.path.isdir(p)])

def index_by_stem(paths: List[str]) -> Dict[str, str]:
    return {os.path.splitext(os.path.basename(p))[0]: p for p in paths}

def _paired_crop_boxes(lr_w, lr_h, scale, hr_crop):
    lr_crop = hr_crop // scale
    x = random.randint(0, max(0, lr_w - lr_crop))
    y = random.randint(0, max(0, lr_h - lr_crop))
    return (x, y, x+lr_crop, y+lr_crop), (x*scale, y*scale, x*scale+hr_crop, y*scale+hr_crop)

class PairedVSRSeqDataset(Dataset):
    def __init__(self, lr_root, hr_root, scale=2, hr_crop=128, T=5, color_aug=False, output_unroll=1):
        super().__init__()
        assert T % 2 == 1
        if output_unroll < 1:
            raise ValueError('output_unroll must be >= 1')
        self.lr_root = lr_root
        self.hr_root = hr_root
        self.scale = scale
        self.hr_crop = hr_crop
        self.T = T
        self.output_unroll = int(output_unroll)
        # U consecutive center outputs require T + U - 1 source frames.
        # output_unroll=1 preserves the original dataset behavior exactly.
        self.sample_len = self.T + self.output_unroll - 1
        self.color_aug = color_aug
        self.seqs = []
        for sd in list_seq_dirs(lr_root):
            seq_name = os.path.basename(sd)
            lr_frames = list_images(sd)
            hr_frames = list_images(os.path.join(hr_root, seq_name))
            lr_map = index_by_stem(lr_frames)
            hr_map = index_by_stem(hr_frames)
            stems = sorted(set(lr_map.keys()) & set(hr_map.keys()))
            if len(stems) < self.sample_len:
                continue
            lr_list = [lr_map[s] for s in stems]
            hr_list = [hr_map[s] for s in stems]
            self.seqs.append((seq_name, lr_list, hr_list))
        self.index = []
        for si, (_, lr_list, _) in enumerate(self.seqs):
            for start in range(0, len(lr_list) - self.sample_len + 1):
                self.index.append((si, start))

    def __len__(self):
        return len(self.index)

    def _read_img(self, p):
        return Image.open(p).convert('RGB')

    def _consistent_color(self, imgs):
        if not self.color_aug:
            return imgs
        b = 1.0 + (random.random()*0.2 - 0.1)
        c = 1.0 + (random.random()*0.2 - 0.1)
        out = [TF.adjust_brightness(im, b) for im in imgs]
        out = [TF.adjust_contrast(im, c) for im in out]
        return out

    def __getitem__(self, idx):
        si, start = self.index[idx]
        seq_name, lr_list, hr_list = self.seqs[si]

        win_lr_paths = lr_list[start:start + self.sample_len]
        win_hr_paths = hr_list[start:start + self.sample_len]

        imgs_lr = [self._read_img(p) for p in win_lr_paths]
        imgs_hr = [self._read_img(p) for p in win_hr_paths]

        lr_w, lr_h = imgs_lr[0].size
        lr_box, hr_box = _paired_crop_boxes(lr_w, lr_h, self.scale, self.hr_crop)

        imgs_lr = [im.crop(lr_box) for im in imgs_lr]
        imgs_hr = [im.crop(hr_box) for im in imgs_hr]

        # apply the same color aug to both LR and HR so they stay paired
        if self.color_aug:
            all_imgs = self._consistent_color(imgs_lr + imgs_hr)
            imgs_lr = all_imgs[:len(imgs_lr)]
            imgs_hr = all_imgs[len(imgs_lr):]

        imgs_lr_t = [to_tensor(im) for im in imgs_lr]
        imgs_hr_t = [to_tensor(im) for im in imgs_hr]

        return imgs_lr_t, imgs_hr_t


    def collate_next(self, loader):
        try:
            batch = next(self._iter)
        except AttributeError:
            self._iter = iter(loader)
            batch = next(self._iter)
        except StopIteration:
            self._iter = iter(loader)
            batch = next(self._iter)
        B = len(batch)
        T = len(batch[0][0])
        lr_stack = []
        for t in range(T):
            lr_t = torch.stack([batch[b][0][t] for b in range(B)], dim=0)
            lr_stack.append(lr_t)
        hr_center = torch.stack([batch[b][1] for b in range(B)], dim=0)
        return lr_stack, hr_center

class ValVSRSequenceLoader(Dataset):
    def __init__(self, lr_root, hr_root, scale=2, seq_len=None):
        super().__init__()
        self.scale = scale
        self.pairs = []
        for sd in list_seq_dirs(lr_root):
            seq_name = os.path.basename(sd)
            lr_frames = list_images(sd)
            hr_frames = list_images(os.path.join(hr_root, seq_name))
            lr_map = index_by_stem(lr_frames)
            hr_map = index_by_stem(hr_frames)
            stems = sorted(set(lr_map.keys()) & set(hr_map.keys()))
            if seq_len is not None:
                stems = stems[:seq_len]
            self.pairs.append((seq_name, [lr_map[s] for s in stems], [hr_map[s] for s in stems]))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        seq_name, lr_list, hr_list = self.pairs[idx]
        imgs_lr = [to_tensor(Image.open(p).convert("RGB")) for p in lr_list]  # no .unsqueeze(0)
        imgs_hr = [to_tensor(Image.open(p).convert("RGB")) for p in hr_list]  # no .unsqueeze(0)
        return imgs_lr, imgs_hr, seq_name, list(range(len(lr_list)))
