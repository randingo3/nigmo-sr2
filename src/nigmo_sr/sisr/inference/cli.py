"""SISR inference CLIs.

``main``:       one folder of LR images       (was infer_sisr_gan.py / infer_sisr_gan_unet.py)
``batch_main``: every subfolder of an LR root (was batchLR.py); the model is loaded once
"""
import argparse
import os
import sys

import torch

from ...common.image_io import list_dirs
from ...common.log import ensure_console_safe
from .loader import load_generator, prepare_for_inference
from .runner import RunOptions, run_folder


def _common_args(ap):
    ap.add_argument("--ckpt", type=str, required=True, help="any SISR checkpoint (arch auto-detected)")
    ap.add_argument("--arch", type=str, default="auto", choices=["auto", "edsr", "blindsr_unet", "plksr", "hat", "dat"])
    ap.add_argument("--batch", type=int, default=1, help="images per forward (same HxW required)")
    ap.add_argument("--tile", type=int, default=0, help="LR tile size (0 = whole image)")
    ap.add_argument("--tile_pad", type=int, default=24, help="LR overlap/padding around each tile")
    ap.add_argument("--tile_batch", type=int, default=8, help="tiles per forward when tiling")
    ap.add_argument("--channels_last", action="store_true", help="NHWC for faster convs on Ampere")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model (PyTorch 2.x)")
    ap.add_argument("--fp32", action="store_true", help="disable AMP (use fp32)")
    ap.add_argument("--async_save", action="store_true", help="save images in a background thread")
    ap.add_argument("--out_ext", type=str, default="png", choices=["png", "webp", "jpg", "jpeg"])
    ap.add_argument("--webp_quality", type=int, default=95)
    ap.add_argument("--jpg_quality", type=int, default=95)
    ap.add_argument("--png_compress_level", type=int, default=1)


def _setup(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    if device.startswith("cuda"):
        torch.cuda.set_device(0)
    G, scale, cfg = load_generator(args.ckpt, device, force_arch=args.arch)
    G = prepare_for_inference(G, channels_last=args.channels_last, compile=args.compile)
    opts = RunOptions(batch=args.batch, tile=args.tile, tile_pad=args.tile_pad, tile_batch=args.tile_batch,
                      use_amp=(not args.fp32) and device.startswith("cuda"), channels_last=args.channels_last,
                      async_save=args.async_save, out_ext=args.out_ext, webp_quality=args.webp_quality,
                      jpg_quality=args.jpg_quality, png_compress_level=args.png_compress_level)
    return device, G, scale, cfg, opts


def main(argv=None):
    ensure_console_safe()
    ap = argparse.ArgumentParser(description="Super-resolve a folder of images.")
    ap.add_argument("--lr_dir", type=str, default="LR")
    ap.add_argument("--out_dir", type=str, default="results")
    _common_args(ap)
    args = ap.parse_args(argv)
    device, G, scale, cfg, opts = _setup(args)
    with torch.no_grad():
        run_folder(G, scale, args.lr_dir, args.out_dir, device, opts)
    print(f"Model config: {cfg}")
    return 0


def batch_main(argv=None):
    ensure_console_safe()
    ap = argparse.ArgumentParser(description="Super-resolve every subfolder of --lr_root into --out_root/<name>.")
    ap.add_argument("--lr_root", type=str, default="LR")
    ap.add_argument("--out_root", type=str, default="results")
    _common_args(ap)
    args = ap.parse_args(argv)
    if not os.path.isdir(args.lr_root):
        print(f"Error: LR folder not found: {args.lr_root}", file=sys.stderr)
        return 1
    subfolders = list_dirs(args.lr_root)
    if not subfolders:
        print(f"No subfolders found in {args.lr_root}")
        return 0
    device, G, scale, cfg, opts = _setup(args)
    for sub in subfolders:
        name = os.path.basename(sub)
        print(f"\nProcessing: {name}")
        with torch.no_grad():
            run_folder(G, scale, sub, os.path.join(args.out_root, name), device, opts)
    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
