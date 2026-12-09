"""Generate a frozen, recorded degraded validation set paired with valHR.

Saves exact degraded LR tiles plus a JSON manifest recording every tile's
preset, seed, and sampled op chain so multiple architectures can be benchmarked
apples-to-apples even if training presets change later.

    python scripts/build_fixed_val_sisr.py ^
        --val_hr T:\_CodexProjects\_Upscaling\_datasets\augtest4\valHR ^
        --out_dir results\val_benchmarks\augtest4_x2 ^
        --scale 2 --degrade_pad_hr 12 --seed 2026
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

import _bootstrap  # noqa: F401
from PIL import Image

from nigmo_sr.common.image_io import list_images
from nigmo_sr.sisr.data.transforms import _reflect_pad
from nigmo_sr.sisr.degradation import load_training_presets, run_preset, seed_context


def _md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val_hr", required=True, help="source valHR directory")
    ap.add_argument("--out_dir", required=True, help="output benchmark directory (writes valHR/, valLR/, manifest.json)")
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--degrade_pad_hr", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)

    hr_paths = sorted(list_images(args.val_hr, recursive=True))
    if not hr_paths:
        raise FileNotFoundError(f"No images found in {args.val_hr}")

    presets = load_training_presets()
    preset_names = list(presets.keys())

    out_hr_dir = os.path.join(args.out_dir, "valHR")
    out_lr_dir = os.path.join(args.out_dir, "valLR")
    os.makedirs(out_hr_dir, exist_ok=True)
    os.makedirs(out_lr_dir, exist_ok=True)

    pad_hr_eff = (max(0, int(args.degrade_pad_hr)) // args.scale) * args.scale
    pad_lr = pad_hr_eff // args.scale

    records = []
    for idx, src_path in enumerate(hr_paths):
        fname = os.path.basename(src_path)
        stem = os.path.splitext(fname)[0]
        # Cycle evenly across every preset so every degradation family is tested.
        preset_name = preset_names[idx % len(preset_names)]
        tile_seed = int(args.seed + idx * 97)

        hr = Image.open(src_path).convert("RGB")
        w, h = hr.size
        lr_size = (w // args.scale, h // args.scale)

        with seed_context(tile_seed):
            if pad_lr > 0:
                hr_pad = _reflect_pad(hr, pad_hr_eff)
                lr_pad_size = (lr_size[0] + 2 * pad_lr, lr_size[1] + 2 * pad_lr)
                lr_pad, log = run_preset(hr_pad, preset_name=preset_name, out_size=lr_pad_size, scale_factor=args.scale)
                lr = lr_pad.crop((pad_lr, pad_lr, pad_lr + lr_size[0], pad_lr + lr_size[1]))
            else:
                lr, log = run_preset(hr, preset_name=preset_name, out_size=lr_size, scale_factor=args.scale)

        dst_hr = os.path.join(out_hr_dir, f"{stem}.png")
        dst_lr = os.path.join(out_lr_dir, f"{stem}.png")
        hr.save(dst_hr, compress_level=1)
        lr.save(dst_lr, compress_level=1)

        records.append({
            "index": idx,
            "filename": f"{stem}.png",
            "source_hr": src_path,
            "hr_size": [w, h],
            "lr_size": [lr.size[0], lr.size[1]],
            "preset": preset_name,
            "seed": tile_seed,
            "degrade_pad_hr": pad_hr_eff,
            "ops": log.get("ops", []),
            "op_order": log.get("op_order", ""),
            "lr_md5": _md5_file(dst_lr),
            "hr_md5": _md5_file(dst_hr),
        })

    manifest = {
        "scale": args.scale,
        "degrade_pad_hr": pad_hr_eff,
        "seed": args.seed,
        "presets_available": preset_names,
        "num_tiles": len(records),
        "tiles": records,
    }
    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[val-bench] wrote {len(records)} fixed degraded tiles across {len(preset_names)} presets -> {args.out_dir}")
    for r in records:
        print(f"  {r['filename']:16s} | {r['preset']:20s} | seed={r['seed']} | {r['op_order']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
