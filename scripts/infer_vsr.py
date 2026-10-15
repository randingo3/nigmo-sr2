"""VSR inference for VSRNet / PropVSR / BasicVSR++ checkpoints (arch auto-detected)."""
import _bootstrap  # noqa: F401  (adds ../src to sys.path if the package isn't installed)
import sys

from nigmo_sr.vsr.inference.cli import main

if __name__ == "__main__":
    sys.exit(main())
