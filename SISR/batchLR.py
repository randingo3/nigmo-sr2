#!/usr/bin/env python3
from pathlib import Path
import subprocess
import sys

# Base folders
LR_ROOT = Path("LR")
RESULTS_ROOT = Path("results")

# Command settings
SCRIPT_NAME = "infer_sisr_gan_unet.py"
CKPT_PATH = "models/augtest3-p2p3-s2-114k.pt"

COMMON_ARGS = [
    "--ckpt", CKPT_PATH,
    "--batch", "2",
    "--channels_last",
    "--out_ext", "png",
    "--webp_quality", "95",
    "--async_save",
]


def main() -> int:
    if not LR_ROOT.exists():
        print(f"Error: LR folder not found: {LR_ROOT}", file=sys.stderr)
        return 1

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    # Only include subdirectories directly inside /LR
    subfolders = sorted([p for p in LR_ROOT.iterdir() if p.is_dir()])

    if not subfolders:
        print(f"No subfolders found in {LR_ROOT}")
        return 0

    for subfolder in subfolders:
        out_dir = RESULTS_ROOT / subfolder.name
        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable,
            SCRIPT_NAME,
            "--lr_dir", str(subfolder),
            "--out_dir", str(out_dir),
            *COMMON_ARGS,
        ]

        print(f"\nProcessing: {subfolder.name}")
        print("Running:", " ".join(cmd))

        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"Failed on folder: {subfolder.name}", file=sys.stderr)
            return result.returncode

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())