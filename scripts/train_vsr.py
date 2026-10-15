"""VSR training: python scripts/train_vsr.py {gan,basicvsrpp} [--config X.yaml] [flags]"""
import _bootstrap  # noqa: F401  (adds ../src to sys.path if the package isn't installed)
import sys

from nigmo_sr.vsr.train.cli import main

if __name__ == "__main__":
    sys.exit(main())
