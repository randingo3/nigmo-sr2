"""Evaluate any SISR generator checkpoint against a frozen fixed-val benchmark.

Usage:
    python scripts/eval_fixed_val_sisr.py \
        --ckpt checkpoints/augtest4-blindsrv2-large-unetd/sisr_gan_blindsr_unet_x2_last_G_ema.pt \
        --val_dir results/val_benchmarks/augtest4_x2 \
        --out_dir results/val_benchmarks/augtest4_x2/eval_blindsrv2_6k
"""
import _bootstrap  # noqa: F401
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from nigmo_sr.metrics import psnr as psnr_fn, ssim as ssim_fn
from nigmo_sr.metrics.lpips import LPIPSWrapper
from nigmo_sr.sisr.data import HROnlySISRDataset, PairedSISRDataset
from nigmo_sr.sisr.inference.loader import load_generator
from nigmo_sr.sisr.train.validate import format_val, validate


def _eval_per_tile(G, ds, device, lpips_metric, manifest_tiles):
    """Return deterministic per-tile metrics matching the manifest order."""
    by_name = {t["filename"]: t for t in (manifest_tiles or [])}
    rows = []
    G.eval()
    with torch.no_grad():
        for i in range(len(ds)):
            lr, hr = ds[i]
            lr_b = lr.unsqueeze(0).to(device)
            hr_b = hr.unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                sr = G(lr_b)
            sr_f = sr.float().clamp(0, 1)
            hr_f = hr_b.float()
            p = float(psnr_fn(sr_f, hr_f).item())
            s = float(ssim_fn(sr_f, hr_f).item())
            lp = float(lpips_metric(sr_f, hr_f).item()) if lpips_metric is not None else None
            hr_path = ds.pairs[i][0]
            fname = os.path.basename(hr_path)
            meta = by_name.get(fname, {})
            rows.append({
                "index": i,
                "filename": fname,
                "preset": meta.get("preset", "unknown"),
                "psnr": round(p, 4),
                "ssim": round(s, 5),
                "lpips": round(lp, 6) if lp is not None else None,
            })
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate an SISR checkpoint on a fixed validation benchmark.")
    ap.add_argument("--ckpt", required=True, help="Path to generator checkpoint (.pt)")
    ap.add_argument("--val_dir", required=True, help="Benchmark folder containing valHR/, valLR/, manifest.json")
    ap.add_argument("--out_dir", default=None, help="Optional folder to save unflipped visual triplets + metrics.json")
    ap.add_argument("--step", type=int, default=0, help="Step label used in saved triplet filenames")
    ap.add_argument("--hr_crop", type=int, default=256)
    ap.add_argument("--no_lpips", action="store_true")
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    G, scale, cfg = load_generator(args.ckpt, device=device)

    val_hr = os.path.join(args.val_dir, "valHR")
    val_lr = os.path.join(args.val_dir, "valLR")
    manifest_path = os.path.join(args.val_dir, "manifest.json")
    manifest = json.load(open(manifest_path, "r", encoding="utf-8")) if os.path.isfile(manifest_path) else {}

    ds_clean = HROnlySISRDataset(
        hr_dir=val_hr,
        hr_crop_size=args.hr_crop,
        scale=scale,
        crop_mode="center",
        hflip_prob=0.0,
        vflip_prob=0.0,
        rot90_prob=0.0,
        color_jitter_prob=0.0,
        lr_degrade_prob=0.0,
    )
    ds_deg = PairedSISRDataset(
        hr_dir=val_hr,
        lr_dir=val_lr,
        hr_crop_size=args.hr_crop,
        scale=scale,
        crop_mode="center",
        hflip_prob=0.0,
        vflip_prob=0.0,
        rot90_prob=0.0,
        color_jitter_prob=0.0,
        blur_prob=0.0,
    )
    dl_clean = DataLoader(ds_clean, batch_size=8, shuffle=False, num_workers=0, pin_memory=(device == "cuda"))
    dl_deg = DataLoader(ds_deg, batch_size=8, shuffle=False, num_workers=0, pin_memory=(device == "cuda"))

    lpips_metric = None if args.no_lpips else LPIPSWrapper(net="vgg", device=device)

    clean_m = validate(G, dl_clean, device, save_dir=None, step=args.step, scale=scale, lpips_metric=lpips_metric)
    deg_m = validate(G, dl_deg, device, save_dir=args.out_dir, step=args.step, scale=scale,
                     max_save=len(ds_deg), lpips_metric=lpips_metric)

    print(format_val("VAL/clean", args.step, *clean_m))
    print(format_val("VAL/degraded", args.step, *deg_m))

    per_tile = _eval_per_tile(G, ds_deg, device, lpips_metric, manifest.get("tiles"))
    print("\nPer-tile degraded breakdown:")
    for r in per_tile:
        lp_s = f" | LPIPS {r['lpips']:.4f}" if r["lpips"] is not None else ""
        print(f"  [{r['index']:02d}] {r['filename']} ({r['preset']:<20s}) | PSNR {r['psnr']:5.2f} dB | SSIM {r['ssim']:.4f}{lp_s}")

    summary = {
        "ckpt": os.path.abspath(args.ckpt),
        "val_dir": os.path.abspath(args.val_dir),
        "scale": scale,
        "config": cfg,
        "val_clean": {"psnr": clean_m[0], "ssim": clean_m[1], "lpips": clean_m[2]},
        "val_degraded": {"psnr": deg_m[0], "ssim": deg_m[1], "lpips": deg_m[2]},
        "per_tile_degraded": per_tile,
    }
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        out_json = os.path.join(args.out_dir, "metrics.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved metrics + {len(ds_deg)} unflipped triplets to {args.out_dir}")


if __name__ == "__main__":
    main()
