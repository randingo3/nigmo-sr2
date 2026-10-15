"""Make ``import nigmo_sr`` work from a plain checkout (no ``pip install -e .`` yet)."""
import os
import sys

try:
    import nigmo_sr  # noqa: F401
except ImportError:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
