"""Double-click launcher for Image Script Lab (the degradation preset builder).

Runs without a console window (.pyw). The lab needs only Pillow, numpy and
tkinter (no torch). If the Python that Windows picks for .pyw files lacks
them, the launcher relaunches itself with another installed Python that has
them (found via the ``py`` launcher). Startup errors are shown in a dialog.

Same as: python scripts/degrade_lab.py   or   python -m nigmo_sr.apps.degrade_lab
"""
import os
import re
import subprocess
import sys
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))  # use this checkout's code, installed or not

REQUIRED = "import PIL, numpy, tkinter"
RELAUNCH_FLAG = "NIGMO_LAB_RELAUNCHED"
NO_WINDOW = 0x08000000  # CREATE_NO_WINDOW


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


def _installed_pythons():
    """python.exe paths registered with the Windows ``py`` launcher, newest first."""
    try:
        out = subprocess.run(["py", "-0p"], capture_output=True, text=True, creationflags=NO_WINDOW).stdout
    except Exception:
        return []
    return [m.group(1).strip() for m in re.finditer(r"^\s*-\S+\s+\*?\s*(.+python\.exe)\s*$", out, re.M | re.I)]


def _relaunch_with_working_python():
    if os.environ.get(RELAUNCH_FLAG):
        return False
    me = os.path.normcase(os.path.realpath(sys.executable))
    for exe in _installed_pythons():
        pyw = os.path.join(os.path.dirname(exe), "pythonw.exe")
        if os.path.normcase(os.path.realpath(pyw)) == me or not os.path.isfile(pyw):
            continue
        ok = subprocess.run([exe, "-c", REQUIRED], capture_output=True, creationflags=NO_WINDOW).returncode == 0
        if ok:
            env = dict(os.environ, **{RELAUNCH_FLAG: "1"})
            subprocess.Popen([pyw, os.path.abspath(__file__)], env=env, cwd=ROOT)
            return True
    return False


if __name__ == "__main__":
    try:
        from nigmo_sr.apps.degrade_lab.app import main
    except ImportError as exc:
        if _relaunch_with_working_python():
            sys.exit(0)
        _show_error(f"{exc}\n\nPython: {sys.executable}\n"
                    "No installed Python has Pillow + numpy. Install them for this one:\n"
                    f'    "{sys.executable.replace("pythonw", "python")}" -m pip install pillow numpy\n\n'
                    + traceback.format_exc())
        sys.exit(1)
    try:
        main()
    except Exception:
        _show_error(traceback.format_exc())
        sys.exit(1)
