"""Double-click launcher support (stdlib only, so it works before dependencies are known).

``launch(module, requires, title)`` imports ``module`` and calls its ``main()``.
If the Python that Windows picked for the .pyw file lacks a requirement, it
relaunches the .pyw with the first installed Python (via the ``py`` launcher)
that has them all; otherwise it shows the error in a dialog.
"""
import importlib
import os
import re
import subprocess
import sys
import traceback

RELAUNCH_FLAG = "NIGMO_LAB_RELAUNCHED"
NO_WINDOW = 0x08000000  # CREATE_NO_WINDOW


def _show_error(title, text):
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(title, text[-3000:])
        root.destroy()
    except Exception:
        print(text, file=sys.stderr)


def _installed_pythons():
    try:
        out = subprocess.run(["py", "-0p"], capture_output=True, text=True, creationflags=NO_WINDOW).stdout
    except Exception:
        return []
    return [m.group(1).strip() for m in re.finditer(r"^\s*-\S+\s+\*?\s*(.+python\.exe)\s*$", out, re.M | re.I)]


def _relaunch(script, requires):
    if os.environ.get(RELAUNCH_FLAG):
        return False
    check = "import " + ", ".join(requires)
    me = os.path.normcase(os.path.realpath(sys.executable))
    for exe in _installed_pythons():
        pyw = os.path.join(os.path.dirname(exe), "pythonw.exe")
        if os.path.normcase(os.path.realpath(pyw)) == me or not os.path.isfile(pyw):
            continue
        if subprocess.run([exe, "-c", check], capture_output=True, creationflags=NO_WINDOW).returncode == 0:
            env = dict(os.environ, **{RELAUNCH_FLAG: "1"})
            subprocess.Popen([pyw, os.path.abspath(script)], env=env, cwd=os.path.dirname(os.path.abspath(script)))
            return True
    return False


def launch(script, module, requires, title, install_hint):
    missing = []
    for name in requires:
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    if missing:
        if _relaunch(script, requires):
            return
        _show_error(f"{title} failed to start",
                    f"Missing: {', '.join(missing)}\n\nPython: {sys.executable}\n"
                    f"No installed Python has everything {title} needs. Install for this one:\n"
                    f'    "{sys.executable.replace("pythonw", "python")}" -m pip install {install_hint}\n')
        return
    try:
        importlib.import_module(module).main()
    except Exception:
        _show_error(f"{title} failed to start", traceback.format_exc())
