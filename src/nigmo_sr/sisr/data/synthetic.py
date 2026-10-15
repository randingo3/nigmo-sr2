"""HR-only dataset with simple bicubic + blur/noise degradation (quick experiments)."""
import math, random, glob, os
from typing import Tuple
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from PIL import Image
from torchvision.transforms.functional import to_tensor

class TileSRDataset(Dataset):
    """
    Expects a directory of HR tiles (e.g., PNG/JPG), arbitrary sizes (e.g., 256x256).
    Produces (lr, hr) tensors in [0,1] with:
      - hr_crop_size: e.g., 128/192/256 (<= min HR dimension)
      - scale in {1,2,4}
      - crop_mode: 'center' or 'random'
      - optional degrade (blur/noise) before downsampling
    """
    def __init__(
        self,
        hr_dir: str,
        hr_crop_size: int = 128,
        scale: int = 2,
        crop_mode: str = "center",       # 'center' or 'random'
        antialias: bool = True,
        add_blur_prob: float = 0.0,
        add_noise_prob: float = 0.0,
        noise_std_range: Tuple[float, float] = (0.0, 5.0/255.0),
        degrade_on_1x: bool = False,     # if True, apply blur/noise even at 1x
        file_glob: str = "*.*",
    ):
        assert scale in {1,2,4}
        assert crop_mode in {"center", "random"}
        self.hr_paths = sorted(sum([glob.glob(os.path.join(hr_dir, pat)) for pat in [file_glob]], []))
        if not self.hr_paths:
            raise ValueError(f"No images found in {hr_dir}")
        self.hr_crop = hr_crop_size
        self.scale = scale
        self.crop_mode = crop_mode
        self.antialias = antialias
        self.add_blur_prob = add_blur_prob
        self.add_noise_prob = add_noise_prob
        self.noise_std_range = noise_std_range
        self.degrade_on_1x = degrade_on_1x

    def __len__(self):
        return len(self.hr_paths)

    def _pil_to_tensor(self, img: Image.Image) -> torch.Tensor:
        # returns CxHxW in [0,1]
        return to_tensor(img)

    def _maybe_blur(self, img_t: torch.Tensor) -> torch.Tensor:
        # simple 3x3 Gaussian-ish kernel
        if random.random() < self.add_blur_prob:
            kernel = torch.tensor([[1,2,1],[2,4,2],[1,2,1]], dtype=img_t.dtype, device=img_t.device)
            kernel = kernel[None,None,:,:] / kernel.sum()
            c, h, w = img_t.shape
            k = kernel.repeat(c,1,1,1)
            img_t = F.pad(img_t.unsqueeze(0), (1,1,1,1), mode='reflect')
            img_t = F.conv2d(img_t, k, groups=c).squeeze(0)
        return img_t

    def _maybe_noise(self, img_t: torch.Tensor) -> torch.Tensor:
        if random.random() < self.add_noise_prob:
            std = random.uniform(*self.noise_std_range)
            noise = torch.randn_like(img_t) * std
            img_t = (img_t + noise).clamp(0.0, 1.0)
        return img_t

    def _center_or_random_crop(self, img: Image.Image, size: int, mode: str) -> Image.Image:
        W, H = img.size
        if W < size or H < size:
            # upsample small images minimally so we can crop
            scale_up = max(size/W, size/H)
            newW, newH = math.ceil(W*scale_up), math.ceil(H*scale_up)
            img = img.resize((newW, newH), Image.BICUBIC)
            W, H = img.size
        if mode == "center":
            left = (W - size)//2
            top  = (H - size)//2
        else:
            left = random.randint(0, W - size)
            top  = random.randint(0, H - size)
        return img.crop((left, top, left + size, top + size))

    def __getitem__(self, idx):
        # load HR tile
        hr = Image.open(self.hr_paths[idx]).convert("RGB")
        hr = self._center_or_random_crop(hr, self.hr_crop, self.crop_mode)
        hr_t = self._pil_to_tensor(hr)  # CxH'xW' in [0,1]

        # optional degrade before down/up sampling
        degrade = (self.scale == 1 and self.degrade_on_1x) or (self.scale > 1)
        if degrade:
            hr_t = self._maybe_blur(hr_t)
            hr_t = self._maybe_noise(hr_t)

        # create LR according to scale
        if self.scale == 1:
            lr_t = hr_t.clone()
        else:
            H, W = hr_t.shape[-2:]
            lrH, lrW = H // self.scale, W // self.scale
            # antialiased downsample
            lr_t = F.interpolate(hr_t.unsqueeze(0), size=(lrH, lrW),
                                 mode="bicubic", align_corners=False,
                                 antialias=self.antialias).squeeze(0)

        return lr_t, hr_t
