"""Double-click launcher for the Training Launcher (builds training command lines).

Needs only tkinter and PyYAML (no torch). If the Python Windows picks for .pyw
files lacks them, another installed Python that has them is used.

Same as: python scripts/train_launcher.py   or   python -m nigmo_sr.apps.train_launcher
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from nigmo_sr.apps._launch import launch  # noqa: E402  (stdlib only)

if __name__ == "__main__":
    launch(__file__, "nigmo_sr.apps.train_launcher.app", ("tkinter", "yaml"), "Training Launcher", "pyyaml")
