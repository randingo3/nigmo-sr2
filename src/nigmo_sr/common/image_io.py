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
