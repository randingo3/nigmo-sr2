"""Write N randomly degraded variations of one image plus a CSV of the sampled
parameters, to eyeball what a preset does.

    python -m nigmo_sr.sisr.degradation.preview HR.png -n 25 --preset test5+chroabb
"""
import argparse
import csv
import os
from typing import Optional

from PIL import Image

from .pipeline import DEFAULT_SCALE_FACTOR, run_preset

_PREFERRED_COLUMNS = ["output_file", "preset", "downscale_width", "downscale_height",
                      "resize_resample", "jpeg_quality", "op_order"]


def process_once(base_img: Image.Image, out_filename: str, preset_name: Optional[str] = None,
                 scale_factor: Optional[int] = None):
    img, params = run_preset(base_img.convert("RGB"), preset_name=preset_name, out_size=None,
                             scale_factor=int(scale_factor or DEFAULT_SCALE_FACTOR))
    params["output_file"] = out_filename
    return img, params


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("-n", "--num", type=int, default=25)
    ap.add_argument("--preset", default=None, help="preset name (default: random per output)")
    ap.add_argument("--scale_factor", type=int, default=DEFAULT_SCALE_FACTOR)
    ap.add_argument("--out_dir", default="degrade_preview")
    ap.add_argument("--pattern", default="output_{:02d}.jpg")
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    base_img = Image.open(args.image).convert("RGB")
    rows = []
    for i in range(args.num):
        out_path = os.path.join(args.out_dir, args.pattern.format(i))
        img, params = process_once(base_img, out_path, args.preset, args.scale_factor)
        img.save(out_path, quality=95)
        print("Saved", out_path)
        rows.append(params)

    keys = set().union(*(r.keys() for r in rows)) - set(_PREFERRED_COLUMNS)
    log_path = os.path.join(args.out_dir, "degrade_log.csv")
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_PREFERRED_COLUMNS + sorted(keys))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Logged parameters for {len(rows)} images to {log_path}")


if __name__ == "__main__":
    main()
