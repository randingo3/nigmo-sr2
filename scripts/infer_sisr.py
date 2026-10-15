"""Super-resolve a folder of images (EDSR / BlindSR UNet auto-detected)."""
import _bootstrap  # noqa: F401  (adds ../src to sys.path if the package isn't installed)
import sys

from nigmo_sr.sisr.inference.cli import main

if __name__ == "__main__":
    sys.exit(main())
