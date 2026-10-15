"""SISR training: python scripts/train_sisr.py {supervised,gan,gan-hronly} [--config X.yaml] [flags]"""
import _bootstrap  # noqa: F401  (adds ../src to sys.path if the package isn't installed)
import sys

from nigmo_sr.sisr.train.cli import main

if __name__ == "__main__":
    sys.exit(main())
