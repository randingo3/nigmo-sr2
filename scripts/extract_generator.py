"""Strip the generator out of a full training checkpoint (G/D/optimizers/...).

    python scripts/extract_generator.py run_12000_GD.pt run_12000_G.pt

Works for SISR and VSR checkpoints in any format the repo has written. If the
source has arch metadata it is kept, so inference needs no size flags.
"""
import _bootstrap  # noqa: F401  (adds ../src to sys.path if the package isn't installed)
import argparse
import sys

import torch

from nigmo_sr.common.checkpoint import FORMAT_VERSION, arch_from_checkpoint, extract_generator_state, save_ckpt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    args = ap.parse_args(argv)
    obj = torch.load(args.src, map_location="cpu")
    payload = {"G": extract_generator_state(obj), "format": FORMAT_VERSION}
    arch = arch_from_checkpoint(obj)
    if arch:
        payload["arch"] = arch
    save_ckpt(payload, args.dst)
    print(f"saved {args.dst} ({len(payload['G'])} tensors{', with arch metadata' if arch else ''})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
