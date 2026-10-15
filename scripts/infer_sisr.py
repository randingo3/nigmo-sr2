"""Super-resolve a folder of images (EDSR / BlindSR UNet auto-detected)."""
import sys

from nigmo_sr.sisr.inference.cli import main

if __name__ == "__main__":
    sys.exit(main())
