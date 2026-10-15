"""Double-click launcher for Image Script Lab (the degradation preset builder).

Runs without a console window (.pyw). Needs only Pillow, numpy and tkinter
(no torch), so any Python 3.9+ with Pillow + numpy works. If startup fails,
the error is shown in a dialog instead of disappearing silently.

Same as: python scripts/degrade_lab.py   or   python -m nigmo_sr.apps.degrade_lab
"""
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))  # use this checkout's code, installed or not


def _show_error(text):
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Image Script Lab failed to start", text[-3000:])
        root.destroy()
    except Exception:
        print(text, file=sys.stderr)


if __name__ == "__main__":
    try:
        from nigmo_sr.apps.degrade_lab.app import main
    except ImportError as exc:
        _show_error(f"{exc}\n\nPython: {sys.executable}\n"
                    "Image Script Lab needs Pillow and numpy:\n    pip install pillow numpy\n\n"
                    + traceback.format_exc())
        sys.exit(1)
    try:
        main()
    except Exception:
        _show_error(traceback.format_exc())
        sys.exit(1)
