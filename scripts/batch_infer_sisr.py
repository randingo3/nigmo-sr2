"""Super-resolve every subfolder of --lr_root into --out_root/<name> (model loaded once)."""
import sys

from nigmo_sr.sisr.inference.cli import batch_main

if __name__ == "__main__":
    sys.exit(batch_main())
