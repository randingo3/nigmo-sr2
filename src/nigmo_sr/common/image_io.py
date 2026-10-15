"""Image file discovery shared by the datasets (and, later, inference IO)."""
import glob
import os
from typing import Dict, List

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")


def is_image(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in IMG_EXTS


def list_images(folder: str, recursive: bool = False) -> List[str]:
    """Sorted image files in ``folder`` (optionally all subfolders)."""
    if recursive:
        paths = [os.path.join(root, fn) for root, _, files in os.walk(folder) for fn in files if is_image(fn)]
    else:
        paths = [p for p in glob.glob(os.path.join(folder, "*")) if os.path.isfile(p) and is_image(p)]
    return sorted(paths)


def list_dirs(folder: str) -> List[str]:
    return sorted(p for p in glob.glob(os.path.join(folder, "*")) if os.path.isdir(p))


def index_by_stem(paths: List[str]) -> Dict[str, str]:
    """``{"frame_0001": "/path/frame_0001.png"}``: pairs LR/HR files by name."""
    return {os.path.splitext(os.path.basename(p))[0]: p for p in paths}


# --------------------------------------------------------------------------
# Tensor <-> file
# --------------------------------------------------------------------------

def load_image(path: str, *, batch_dim: bool = False, pin: bool = False):
    """RGB image as float tensor in [0,1]: [3,H,W] (or [1,3,H,W] with ``batch_dim``)."""
    import numpy as np
    import torch
    from PIL import Image

    arr = np.array(Image.open(path).convert("RGB"), dtype=np.uint8, copy=True)
    t = torch.from_numpy(arr).permute(2, 0, 1).contiguous().float() / 255.0
    if batch_dim:
        t = t.unsqueeze(0).contiguous()
    if pin and torch.cuda.is_available():
        t = t.pin_memory()
    return t


def tensor_to_image(t):
    """[3,H,W] or [1,3,H,W] float tensor in [0,1] -> PIL RGB image."""
    import numpy as np
    from PIL import Image

    if t.dim() == 4:
        t = t[0]
    arr = (t.detach().float().clamp(0, 1) * 255.0).round().byte().cpu().numpy()
    return Image.fromarray(np.transpose(arr, (1, 2, 0)))


def save_image(t, path: str, ext: str = None, webp_quality=95, jpg_quality=95, png_compress_level=1):
    """Save a [3,H,W] tensor; format from ``ext`` (or the path's extension)."""
    ext = (ext or os.path.splitext(path)[1]).lower()
    im = tensor_to_image(t)
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    if ext == ".webp":
        im.save(path, format="WEBP", quality=webp_quality, method=6)
    elif ext in (".jpg", ".jpeg"):
        im.save(path, format="JPEG", quality=jpg_quality, optimize=False)
    elif ext == ".png":
        im.save(path, format="PNG", compress_level=png_compress_level, optimize=False)
    else:
        im.save(path)
