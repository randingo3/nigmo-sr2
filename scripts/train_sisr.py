"""SISR training: python scripts/train_sisr.py {supervised,gan,gan-hronly} [--config X.yaml] [flags]"""
import sys

from nigmo_sr.sisr.train.cli import main

if __name__ == "__main__":
    sys.exit(main())
