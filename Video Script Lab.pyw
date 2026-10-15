"""Double-click launcher for Video Script Lab (the video degradation preset builder).

Needs Pillow, numpy, tkinter and PyAV (no torch). If the Python Windows picks
for .pyw files lacks them, another installed Python that has them is used.

Same as: python scripts/video_lab.py   or   python -m nigmo_sr.apps.video_lab
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from nigmo_sr.apps._launch import launch  # noqa: E402  (stdlib only)

if __name__ == "__main__":
    launch(__file__, "nigmo_sr.apps.video_lab.app", ("PIL", "numpy", "tkinter", "av"),
           "Video Script Lab", "pillow numpy av")
