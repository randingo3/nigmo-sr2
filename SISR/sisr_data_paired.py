import os, glob, random
from typing import Optional, Tuple, Dict, List
from PIL import Image, ImageFilter
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import to_tensor

def list_images(d):
    exts = (".png",".jpg",".jpeg",".bmp",".webp")
    return [p for p in glob.glob(os.path.join(d, "*")) if p.lower().endswith(exts)]

def index_by_stem(paths: List[str]) -> Dict[str, str]:
    return {os.path.splitext(os.path.basename(p))[0]: p for p in paths}

class PairedSISRDataset(Dataset):
    """
    SISR paired dataset with alignment-safe cropping + optional paired augmentations.
    Folders: HR, LR (optional); valHR, valLR use the same class.
    - scale: 1/2/4 or None -> infer from sizes (recommended if LR exists)
    - hr_crop_size: e.g., 128/192/256 (must be divisible by scale when scale>1)
    - crop_mode: 'random' or 'center' (random snaps to multiples of scale)
    Augmentations (paired):
      * hflip_prob, vflip_prob, rot90_prob
      * color jitter (brightness/contrast/saturation/hue) applied to BOTH HR and LR
      * gaussian blur (toggle) applied to 'lr_only' or 'both'
    """
    def __init__(self,
                 hr_dir: str,
                 lr_dir: Optional[str] = None,
                 hr_crop_size: int = 128,
                 scale: Optional[int] = None,
                 crop_mode: str = "random",
                 antialias: bool = True,
                 # --- paired augment toggles ---
                 hflip_prob: float = 0.5,
                 vflip_prob: float = 0.0,
                 rot90_prob: float = 0.0,
                 color_jitter_prob: float = 0.0,
                 cj_brightness: float = 0.1,
                 cj_contrast: float = 0.1,
                 cj_saturation: float = 0.1,
                 cj_hue: float = 0.02,
                 blur_prob: float = 0.0,
                 blur_sigma_min: float = 0.2,
                 blur_sigma_max: float = 1.2,
                 blur_apply_to: str = "lr_only"  # 'lr_only' or 'both'
                 ):
        assert crop_mode in {"random","center"}
        assert blur_apply_to in {"lr_only","both"}
        self.hr_dir, self.lr_dir = hr_dir, lr_dir
        self.hr_crop = hr_crop_size
        self.req_scale = scale
        self.crop_mode = crop_mode
        self.antialias = antialias

        # aug config
        self.hflip_prob = hflip_prob
        self.vflip_prob = vflip_prob
        self.rot90_prob = rot90_prob
        self.cj_prob = color_jitter_prob
        self.cj_b, self.cj_c, self.cj_s, self.cj_h = cj_brightness, cj_contrast, cj_saturation, cj_hue
        self.blur_prob = blur_prob
        self.blur_sigma_min, self.blur_sigma_max = blur_sigma_min, blur_sigma_max
        self.blur_apply_to = blur_apply_to

        hr_paths = list_images(hr_dir)
        if not hr_paths: raise ValueError(f"No images in {hr_dir}")
        hr_index = index_by_stem(hr_paths)

        if lr_dir is not None:
            lr_paths = list_images(lr_dir)
            if not lr_paths: raise ValueError(f"No images in {lr_dir}")
            lr_index = index_by_stem(lr_paths)
            common = sorted(set(hr_index.keys()) & set(lr_index.keys()))
            if not common:
                raise ValueError("No matching filenames between HR and LR.")
            self.pairs = [(hr_index[s], lr_index[s]) for s in common]
        else:
            self.pairs = [(p, None) for p in sorted(hr_index.values())]

    def __len__(self): return len(self.pairs)

    def _infer_scale(self, hr_size: Tuple[int,int], lr_size: Tuple[int,int]) -> int:
        W, H = hr_size; w2, h2 = lr_size
        sx = round(W / max(1, w2)); sy = round(H / max(1, h2))
        if sx != sy: raise ValueError(f"Non-uniform scale inferred: {sx} vs {sy}")
        if sx not in (1,2,4): raise ValueError(f"Inferred scale x{sx} not in (1,2,4).")
        if not (W == w2*sx and H == h2*sx):
            raise ValueError(f"Size mismatch with inferred scale x{sx}: HR {W}x{H}, LR {w2}x{h2}")
        return sx

    def _choose_crop(self, W, H, size, scale):
        if W < size or H < size:
            raise ValueError(f"HR image smaller than crop {size}x{size}: got {W}x{H}")
        if self.crop_mode == "center":
            left = (W - size)//2; top = (H - size)//2
        else:
            step = max(1, scale)  # snap so LR coords are integer-aligned
            left = random.randrange(0, W - size + 1, step)
            top  = random.randrange(0, H - size + 1, step)
        return left, top

    # ---------- paired augmentations ----------
    def _paired_geometric(self, hr_img: Image.Image, lr_img: Image.Image):
        # Horizontal flip
        if random.random() < self.hflip_prob:
            hr_img = hr_img.transpose(Image.FLIP_LEFT_RIGHT)
            lr_img = lr_img.transpose(Image.FLIP_LEFT_RIGHT)
        # Vertical flip
        if random.random() < self.vflip_prob:
            hr_img = hr_img.transpose(Image.FLIP_TOP_BOTTOM)
            lr_img = lr_img.transpose(Image.FLIP_TOP_BOTTOM)
        # 90-degree rotation (clockwise) with prob
        if random.random() < self.rot90_prob:
            hr_img = hr_img.transpose(Image.ROTATE_270)
            lr_img = lr_img.transpose(Image.ROTATE_270)
        return hr_img, lr_img

    def _paired_color_jitter(self, hr_img: Image.Image, lr_img: Image.Image):
        if self.cj_prob <= 0 or random.random() >= self.cj_prob:
            return hr_img, lr_img
        # same random factors for both HR and LR
        b = 1.0 + random.uniform(-self.cj_b, self.cj_b)
        c = 1.0 + random.uniform(-self.cj_c, self.cj_c)
        s = 1.0 + random.uniform(-self.cj_s, self.cj_s)
        h = random.uniform(-self.cj_h, self.cj_h)
        # fixed order for determinism across pairs
        def _apply(img):
            img = TF.adjust_brightness(img, b)
            img = TF.adjust_contrast(img, c)
            img = TF.adjust_saturation(img, s)
            img = TF.adjust_hue(img, h)
            return img
        return _apply(hr_img), _apply(lr_img)

    def _maybe_blur(self, img: Image.Image):
        sigma = random.uniform(self.blur_sigma_min, self.blur_sigma_max)
        return img.filter(ImageFilter.GaussianBlur(radius=sigma))

    def _paired_blur(self, hr_img: Image.Image, lr_img: Image.Image):
        if self.blur_prob <= 0 or random.random() >= self.blur_prob:
            return hr_img, lr_img
        if self.blur_apply_to == "lr_only":
            lr_img = self._maybe_blur(lr_img)
        else:
            hr_img = self._maybe_blur(hr_img)
            lr_img = self._maybe_blur(lr_img)
        return hr_img, lr_img
    # -----------------------------------------

    def __getitem__(self, idx):
        hr_path, lr_path = self.pairs[idx]
        hr_img = Image.open(hr_path).convert("RGB")
        W, H = hr_img.size

        if lr_path is not None:
            lr_img = Image.open(lr_path).convert("RGB")
            w2, h2 = lr_img.size
            scale = self.req_scale if self.req_scale is not None else self._infer_scale((W,H), (w2,h2))
        else:
            if self.req_scale is None:
                raise ValueError("When lr_dir is None, set scale explicitly (1/2/4).")
            lr_img = None
            scale = self.req_scale

        if scale > 1 and (self.hr_crop % scale != 0):
            raise ValueError(f"hr_crop_size {self.hr_crop} must be divisible by scale {scale}")

        # aligned crop on HR (snapped to scale)
        left, top = self._choose_crop(W, H, self.hr_crop, scale)
        hr_crop = hr_img.crop((left, top, left+self.hr_crop, top+self.hr_crop))

        if scale == 1:
            lr_crop = lr_img.crop((left, top, left+self.hr_crop, top+self.hr_crop)) if lr_img is not None else hr_crop.copy()
        else:
            lr_size = self.hr_crop // scale
            if lr_img is not None:
                lrl, lrt = left // scale, top // scale
                lr_crop = lr_img.crop((lrl, lrt, lrl+lr_size, lrt+lr_size))
            else:
                # synthesize LR (kept for completeness)
                hr_t = to_tensor(hr_crop).unsqueeze(0)
                lr_t = F.interpolate(hr_t, size=(lr_size, lr_size),
                                     mode="bicubic", align_corners=False,
                                     antialias=self.antialias).squeeze(0)
                lr_crop = TF.to_pil_image(lr_t.clamp(0,1))

        # ----- paired augmentations (geometric -> color -> optional blur) -----
        hr_crop, lr_crop = self._paired_geometric(hr_crop, lr_crop)
        hr_crop, lr_crop = self._paired_color_jitter(hr_crop, lr_crop)
        hr_crop, lr_crop = self._paired_blur(hr_crop, lr_crop)

        # To tensor
        hr_t = to_tensor(hr_crop)
        lr_t = to_tensor(lr_crop)
        return lr_t, hr_t
