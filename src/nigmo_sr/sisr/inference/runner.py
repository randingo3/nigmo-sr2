"""Super-resolve every image in a folder (same-size images are batched)."""
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
from PIL import Image

from ...common.image_io import list_images, load_image, save_image
from .tiling import forward_tiled_batched, forward_whole


@dataclass
class RunOptions:
    batch: int = 1
    tile: int = 0
    tile_pad: int = 24
    tile_batch: int = 8
    use_amp: bool = True
    channels_last: bool = False
    async_save: bool = False
    out_ext: str = "png"
    webp_quality: int = 95
    jpg_quality: int = 95
    png_compress_level: int = 1


def _sync(device: str):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def run_folder(G, scale: int, lr_dir: str, out_dir: str, device: str, o: RunOptions) -> dict:
    paths = list_images(lr_dir)
    if not paths:
        print(f"No images found in {lr_dir}")
        return {"images": 0, "forward_s": 0.0, "save_s": 0.0}

    sizes: Dict[Tuple[int, int], List[str]] = {}
    for p in paths:
        with Image.open(p) as im:
            W, H = im.size
        sizes.setdefault((H, W), []).append(p)

    os.makedirs(out_dir, exist_ok=True)
    ext = "." + o.out_ext.lower()
    save_kw = dict(webp_quality=o.webp_quality, jpg_quality=o.jpg_quality, png_compress_level=o.png_compress_level)

    def out_path(p):
        return os.path.join(out_dir, f"{os.path.splitext(os.path.basename(p))[0]}_SR{ext}")

    total_fw, total_save, total_imgs = 0.0, 0.0, 0
    bs = max(1, o.batch)
    for (H, W), group in sizes.items():
        print(f"Processing {len(group)} image(s) of size {W}x{H} (LR) in batches of {o.batch}")
        for i in range(0, len(group), bs):
            batch_paths = group[i:i + bs]
            imgs = [load_image(p) for p in batch_paths]
            same = all(img.shape == imgs[0].shape for img in imgs)

            if o.tile == 0 and o.batch > 1 and same:
                _sync(device)
                t0 = time.perf_counter()
                sr_batch = forward_whole(G, torch.stack(imgs, dim=0), device, use_amp=o.use_amp,
                                         channels_last=o.channels_last)
                _sync(device)
                fwd_dt = time.perf_counter() - t0
                total_fw += fwd_dt
                total_imgs += len(batch_paths)
                mpix_out = (sr_batch.shape[-2] * sr_batch.shape[-1] * len(batch_paths)) / 1e6
                print(f"  batch {i // bs + 1}: forward {fwd_dt:.3f}s ({mpix_out / fwd_dt:.1f} MPix/s)")

                t1 = time.perf_counter()
                if o.async_save:
                    with ThreadPoolExecutor(max_workers=min(8, len(batch_paths))) as ex:
                        futs = [ex.submit(save_image, sr_batch[j], out_path(p), ext, **save_kw)
                                for j, p in enumerate(batch_paths)]
                        for f in as_completed(futs):
                            f.result()
                else:
                    for j, p in enumerate(batch_paths):
                        save_image(sr_batch[j], out_path(p), ext, **save_kw)
                total_save += time.perf_counter() - t1
            else:
                for p, img in zip(batch_paths, imgs):
                    _sync(device)
                    t0 = time.perf_counter()
                    if o.tile and o.tile > 0:
                        sr = forward_tiled_batched(G, img, device, scale, tile=o.tile, pad=o.tile_pad,
                                                   tile_batch=o.tile_batch, use_amp=o.use_amp,
                                                   channels_last=o.channels_last)
                    else:
                        sr = forward_whole(G, img.unsqueeze(0), device, use_amp=o.use_amp,
                                           channels_last=o.channels_last)[0]
                    _sync(device)
                    fwd_dt = time.perf_counter() - t0
                    t1 = time.perf_counter()
                    save_image(sr, out_path(p), ext, **save_kw)
                    write_dt = time.perf_counter() - t1
                    total_fw += fwd_dt
                    total_save += write_dt
                    total_imgs += 1
                    mpix_out = (sr.shape[-2] * sr.shape[-1]) / 1e6
                    print(f"{os.path.basename(p)} | {W}x{H} -> {sr.shape[-2]}x{sr.shape[-1]} | "
                          f"forward {fwd_dt:.3f}s ({mpix_out / fwd_dt:.1f} MPix/s) | save {write_dt:.3f}s")

    print(f"TOTAL | forward {total_fw:.2f}s | save {total_save:.2f}s | images {total_imgs}")
    return {"images": total_imgs, "forward_s": total_fw, "save_s": total_save}
