"""Shrink a PropVSR checkpoint to fewer trunk blocks (depth-remapped init + optional KD)."""
import _bootstrap  # noqa: F401  (adds ../src to sys.path if the package isn't installed)
import sys

from nigmo_sr.vsr.distill.cli import main

if __name__ == "__main__":
    sys.exit(main())
