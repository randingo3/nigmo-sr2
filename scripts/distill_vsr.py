"""Shrink a PropVSR checkpoint to fewer trunk blocks (depth-remapped init + optional KD)."""
import sys

from nigmo_sr.vsr.distill.cli import main

if __name__ == "__main__":
    sys.exit(main())
