"""VSR training: python scripts/train_vsr.py {gan,basicvsrpp} [--config X.yaml] [flags]"""
import sys

from nigmo_sr.vsr.train.cli import main

if __name__ == "__main__":
    sys.exit(main())
