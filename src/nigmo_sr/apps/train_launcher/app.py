"""Training Launcher: fill in a trainer's flags, get the command line (local shell or Colab cell).

The form comes from the trainer's own argparse parser and the command is checked with
it, so what you copy is what the trainer accepts. No torch needed.
"""
import json
import os
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional

from ..widgets import ScrollFrame
from ..degrade_lab.param_tips import HoverTip
from . import model as M

APP_NAME = "Training Launcher"
ACCENT = "#2f6feb"
MUTED = "#8a8f98"
ERROR = "#c62828"
OK = "#2e7d32"
WARN = "#b26a00"
NONE_CONFIG = "(no config)"


class FieldRow:
    """One flag: label, input widget, optional browse button, default hint."""

    def __init__(self, app: "LauncherApp", parent, row: int, f: M.Field):
        self.app, self.f = app, f
        self.label = ttk.Label(parent, text=f.flag[2:], style="Field.TLabel", cursor="hand2")
        self.label.grid(row=row, column=0, sticky="w", padx=(6, 10), pady=1)
        self.label.bind("<Double-Button-1>", lambda _e: self.reset())
        self.browse = None
        if f.kind == "flag":
            self.var = tk.BooleanVar(value=bool(f.default))
            self.widget = ttk.Checkbutton(parent, variable=self.var)
        else:
            self.var = tk.StringVar(value=f.show(f.default))
            if f.kind == "choice":
                values = [str(c) for c in f.choices]
                if f.default is None:
                    values = [""] + values
                self.widget = ttk.Combobox(parent, textvariable=self.var, values=values, state="readonly", width=24)
            elif f.dest == "dataset":
                self.widget = ttk.Combobox(parent, textvariable=self.var, width=40,
                                           postcommand=lambda: self.widget.configure(values=app.dataset_choices()))
            elif f.dest == "degrade_preset":
                self.widget = ttk.Combobox(parent, textvariable=self.var, width=40,
                                           values=[""] + M.degrade_presets(app.trainer.family))
            else:
                self.widget = ttk.Entry(parent, textvariable=self.var, width=42 if f.kind == "str" else 16)
            if f.browse:
                self.browse = ttk.Button(parent, text="…", width=3, command=self.pick)
                self.browse.grid(row=row, column=2, sticky="w", padx=(4, 0))
        self.widget.grid(row=row, column=1, sticky="w", pady=1)
        self.hint = ttk.Label(parent, text="", style="Hint.TLabel")
        self.hint.grid(row=row, column=3, sticky="w", padx=(10, 6))
        self.widgets = [w for w in (self.label, self.widget, self.browse, self.hint) if w is not None]
        HoverTip([self.label, self.widget], self.tip)
        self.var.trace_add("write", lambda *_: app.changed())

    # values -------------------------------------------------------------------------
    def text(self):
        return self.var.get()

    def set(self, value):
        self.var.set(bool(value) if self.f.kind == "flag" else self.f.show(value))

    def value(self):
        """(typed value, error or None)."""
        try:
            return self.f.parse(self.text()), None
        except ValueError as exc:
            return None, str(exc) or f"not a valid {self.f.kind}"

    def default(self):
        return self.app.defaults.get(self.f.dest, self.f.default)

    def reset(self):
        self.set(self.default())

    def pick(self):
        start = self.text() or str(M.REPO_ROOT)
        start = start if os.path.isabs(start) else str(M.REPO_ROOT / start)
        if self.f.browse == "dir":
            path = filedialog.askdirectory(initialdir=start if os.path.isdir(start) else str(M.REPO_ROOT))
        else:
            path = filedialog.askopenfilename(initialdir=os.path.dirname(start) if os.path.exists(start)
                                              else str(M.REPO_ROOT))
        if path:
            try:  # keep paths inside the repo relative, so the command works on Colab too
                rel = os.path.relpath(path, M.REPO_ROOT)
                path = rel.replace("\\", "/") if not rel.startswith("..") else path
            except ValueError:
                pass
            self.var.set(path)

    # display ------------------------------------------------------------------------
    def refresh(self, error: Optional[str], changed: bool, missing: bool):
        style = "Error.TLabel" if (error or missing) else "Changed.TLabel" if changed else "Field.TLabel"
        self.label.configure(style=style, text=self.f.flag[2:] + (" *" if missing else ""))
        d = self.default()
        src = "config" if (self.app.config and self.f.dest in self.app.config_keys) else "default"
        shown = ("on" if d else "off") if self.f.kind == "flag" else ("none" if d in (None, "") else d)
        self.hint.configure(text=error or (f"{src}: {shown}" if changed or src == "config" else ""),
                            style="ErrorHint.TLabel" if error else "Hint.TLabel")

    def tip(self):
        f, d = self.f, self.default()
        lines = [(f.flag + (f"  ({', '.join(f.aliases)})" if f.aliases else ""), "title"),
                 (f.help or "No description in the trainer.", "text")]
        kind = {"flag": "on/off switch", "choice": "one of: " + ", ".join(map(str, f.choices))}.get(f.kind, f.kind)
        lines.append((f"Type: {kind}", "inactive"))
        lines.append((f"Default: {'none' if d in (None, '') else d}"
                      + ("  (from the config file)" if f.dest in self.app.config_keys else ""), "inactive"))
        if f.required:
            lines.append(("Required.", "active"))
        lines.append(("Double-click the name to reset.", "inactive"))
        return lines

    def matches(self, needle: str) -> bool:
        return not needle or needle in self.f.flag.lower() or needle in self.f.help.lower()


class LauncherApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_NAME)
        self.geometry("1180x900")
        self.minsize(900, 640)
        self._styles()
        self.state_data = self._load_state()
        self.trainer: M.Trainer = M.TRAINERS_BY_KEY.get(self.state_data.get("trainer"), M.TRAINERS[0])
        self.config: Optional[str] = None
        self.config_keys = set()
        self.defaults: Dict[str, object] = {}
        self.rows: Dict[str, FieldRow] = {}
        self.groups: List[tuple] = []
        self.collapsed = set(self.state_data.get("collapsed", []))
        self._job = None
        self._building = False
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        per = self.state_data.get("per_trainer", {}).get(self.trainer.key, {})
        self.load_trainer(self.trainer, per.get("config"), per.get("values", {}))

    # ================================================================== UI
    def _styles(self):
        s = ttk.Style(self)
        s.configure("Field.TLabel", foreground="#1f2328")
        s.configure("Changed.TLabel", foreground=ACCENT, font=("Segoe UI", 9, "bold"))
        s.configure("Error.TLabel", foreground=ERROR, font=("Segoe UI", 9, "bold"))
        s.configure("Hint.TLabel", foreground=MUTED)
        s.configure("ErrorHint.TLabel", foreground=ERROR)
        s.configure("Group.TLabel", font=("Segoe UI", 10, "bold"))
        s.configure("Status.TLabel", font=("Segoe UI", 9, "bold"))

    def _build_ui(self):
        top = ttk.Frame(self, padding=(8, 8, 8, 2))
        top.pack(fill="x")
        ttk.Label(top, text="Trainer").pack(side="left")
        self.trainer_var = tk.StringVar(value=self.trainer.label)
        box = ttk.Combobox(top, textvariable=self.trainer_var, values=[t.label for t in M.TRAINERS],
                           state="readonly", width=38)
        box.pack(side="left", padx=(4, 14))
        box.bind("<<ComboboxSelected>>", lambda _e: self._on_trainer())
        ttk.Label(top, text="Config").pack(side="left")
        self.config_var = tk.StringVar(value=NONE_CONFIG)
        self.config_box = ttk.Combobox(top, textvariable=self.config_var, state="readonly", width=40)
        self.config_box.pack(side="left", padx=(4, 4))
        self.config_box.bind("<<ComboboxSelected>>", lambda _e: self._on_config(self.config_var.get()))
        ttk.Button(top, text="Open…", command=self.open_config).pack(side="left", padx=(0, 4))
        ttk.Button(top, text="Save as config…", command=self.save_config).pack(side="left", padx=(0, 14))
        self.target_var = tk.StringVar(value=self.state_data.get("target", "local"))
        ttk.Label(top, text="Run on").pack(side="left")
        for value, text in (("local", "Local"), ("colab", "Colab")):
            ttk.Radiobutton(top, text=text, value=value, variable=self.target_var,
                            command=self._on_target).pack(side="left", padx=(4, 0))

        bar = ttk.Frame(self, padding=(8, 2, 8, 4))
        bar.pack(fill="x")
        ttk.Label(bar, text="Find flag").pack(side="left")
        self.find_var = tk.StringVar()
        ttk.Entry(bar, textvariable=self.find_var, width=28).pack(side="left", padx=(4, 10))
        self.find_var.trace_add("write", lambda *_: self.apply_filter())
        self.only_changed_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Only changed", variable=self.only_changed_var,
                        command=self.apply_filter).pack(side="left", padx=(0, 10))
        ttk.Button(bar, text="Reset all", command=self.reset_all).pack(side="left")
        ttk.Button(bar, text="Collapse all", command=lambda: self._collapse_all(True)).pack(side="left", padx=(10, 0))
        ttk.Button(bar, text="Expand all", command=lambda: self._collapse_all(False)).pack(side="left", padx=(4, 0))
        self.summary_var = tk.StringVar()
        ttk.Label(bar, textvariable=self.summary_var, style="Hint.TLabel").pack(side="right")

        panes = ttk.PanedWindow(self, orient="vertical")
        panes.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.scroll = ScrollFrame(panes)
        panes.add(self.scroll, weight=3)

        cmd = ttk.Frame(panes, padding=(0, 6, 0, 0))
        panes.add(cmd, weight=1)
        opts = ttk.Frame(cmd)
        opts.pack(fill="x")
        st = self.state_data
        self.local_opts = ttk.Frame(opts)
        ttk.Label(self.local_opts, text="Shell").pack(side="left")
        self.shell_var = tk.StringVar(value=st.get("shell", "powershell" if os.name == "nt" else "bash"))
        sb = ttk.Combobox(self.local_opts, textvariable=self.shell_var, values=list(M.SHELLS), state="readonly", width=11)
        sb.pack(side="left", padx=(4, 10))
        sb.bind("<<ComboboxSelected>>", lambda _e: self.changed())
        ttk.Label(self.local_opts, text="Python").pack(side="left")
        self.python_var = tk.StringVar(value=st.get("python", "python"))
        ttk.Entry(self.local_opts, textvariable=self.python_var, width=30).pack(side="left", padx=(4, 2))
        ttk.Button(self.local_opts, text="…", width=3, command=self.pick_python).pack(side="left", padx=(0, 10))
        self.cd_var = tk.BooleanVar(value=st.get("cd", True))
        ttk.Checkbutton(self.local_opts, text="cd to repo first", variable=self.cd_var,
                        command=self.changed).pack(side="left", padx=(0, 10))
        self.colab_opts = ttk.Frame(opts)
        ttk.Label(self.colab_opts, text="Repo folder on Colab").pack(side="left")
        self.colab_repo_var = tk.StringVar(value=st.get("colab_repo", M.COLAB_REPO))
        ttk.Entry(self.colab_opts, textvariable=self.colab_repo_var, width=30).pack(side="left", padx=(4, 10))
        self.multiline_var = tk.BooleanVar(value=st.get("multiline", True))
        self.unchanged_var = tk.BooleanVar(value=st.get("include_unchanged", False))
        self.common_opts = ttk.Frame(opts)
        ttk.Checkbutton(self.common_opts, text="One flag per line", variable=self.multiline_var,
                        command=self.changed).pack(side="left", padx=(0, 10))
        ttk.Checkbutton(self.common_opts, text="Include unchanged flags", variable=self.unchanged_var,
                        command=self.changed).pack(side="left")
        for v in (self.python_var, self.colab_repo_var):
            v.trace_add("write", lambda *_: self.changed())

        self.cmd_text = tk.Text(cmd, height=9, wrap="none", font=("Consolas", 10), relief="flat",
                                background="#f6f8fa", borderwidth=6)
        self.cmd_text.pack(fill="both", expand=True, pady=(6, 4))
        self.cmd_text.configure(state="disabled")
        bottom = ttk.Frame(cmd)
        bottom.pack(fill="x")
        self.status_var = tk.StringVar()
        self.status = ttk.Label(bottom, textvariable=self.status_var, style="Status.TLabel", wraplength=640, justify="left")
        self.status.pack(side="left", fill="x", expand=True)
        ttk.Button(bottom, text="Save…", command=self.save_command).pack(side="right")
        self.run_btn = ttk.Button(bottom, text="Run in new terminal", command=self.run_local)
        self.run_btn.pack(side="right", padx=(0, 6))
        ttk.Button(bottom, text="Copy", command=self.copy).pack(side="right", padx=(0, 6))
        self.bind_all("<Control-c>", lambda e: None if isinstance(e.widget, (tk.Entry, ttk.Entry, tk.Text)) else self.copy())
        self._on_target(save=False)

    # ================================================================== trainer / config
    def load_trainer(self, trainer: M.Trainer, config: Optional[str] = None, texts: Optional[dict] = None):
        self.trainer = trainer
        self.trainer_var.set(trainer.label)
        configs = M.compatible_configs(trainer)
        self.config_box.configure(values=[NONE_CONFIG] + configs)
        self._set_config(config if config and (config in configs or os.path.isfile(config)) else None)
        self._build_form()
        for dest, text in (texts or {}).items():
            if dest in self.rows:
                self.rows[dest].var.set(text)
        self._on_target(save=False)
        self.changed()

    def _set_config(self, config: Optional[str]):
        try:
            self.defaults = M.effective_defaults(self.trainer, config)
            self.config_keys = set(M.load_config(str(M._abs(config)))) if config else set()
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"Could not read {config}:\n\n{exc}")
            config, self.config_keys = None, set()
            self.defaults = M.effective_defaults(self.trainer, None)
        self.config = config
        if config and config not in self.config_box.cget("values"):
            self.config_box.configure(values=list(self.config_box.cget("values")) + [config])
        self.config_var.set(config or NONE_CONFIG)

    def _on_trainer(self):
        new = next(t for t in M.TRAINERS if t.label == self.trainer_var.get())
        if new is self.trainer:
            return
        self._remember_trainer()
        per = self.state_data.get("per_trainer", {}).get(new.key, {})
        self.load_trainer(new, per.get("config"), per.get("values", {}))

    def _on_config(self, choice: str):
        """Switch config, keeping the flags you changed (others take the config's values)."""
        kept = self._changed_texts()
        self._set_config(None if choice == NONE_CONFIG else choice)
        self._building = True
        for dest, row in self.rows.items():
            row.set(self.defaults.get(dest, row.f.default))
        for dest, text in kept.items():
            self.rows[dest].var.set(text)
        self._building = False
        self.changed()

    def open_config(self):
        path = filedialog.askopenfilename(initialdir=str(M.REPO_ROOT / "configs" / self.trainer.family),
                                          filetypes=[("YAML config", "*.yaml *.yml"), ("All files", "*.*")])
        if path:
            rel = os.path.relpath(path, M.REPO_ROOT)
            self._on_config(rel.replace("\\", "/") if not rel.startswith("..") else path)

    def save_config(self):
        values, errors = self.values()
        if errors:
            messagebox.showerror(APP_NAME, "Fix the highlighted flags first.")
            return
        data = M.config_yaml(self.trainer, values, self.config)
        path = filedialog.asksaveasfilename(initialdir=str(M.REPO_ROOT / "configs" / self.trainer.family),
                                            defaultextension=".yaml", filetypes=[("YAML config", "*.yaml")])
        if not path:
            return
        try:
            import yaml
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(f"# {self.trainer.label}: python {self.trainer.script} {self.trainer.mode} --config <this file>\n")
                yaml.safe_dump(data, fh, sort_keys=False)
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"Could not save:\n\n{exc}")
            return
        rel = os.path.relpath(path, M.REPO_ROOT)
        rel = rel.replace("\\", "/") if not rel.startswith("..") else path
        self.load_trainer(self.trainer, rel, {})
        self.status_var.set(f"Saved {rel} ({len(data)} values) and switched to it.")

    # ================================================================== form
    def _build_form(self):
        self._building = True
        for child in self.scroll.inner.winfo_children():
            child.destroy()
        self.rows, self.groups = {}, []
        fields = M.fields_for(self.trainer.build_parser())
        order = list(dict.fromkeys(f.group for f in fields))
        for gi, title in enumerate(order):
            head = ttk.Label(self.scroll.inner, text="", style="Group.TLabel", cursor="hand2")
            head.grid(row=2 * gi, column=0, sticky="w", pady=(10 if gi else 2, 2))
            body = ttk.Frame(self.scroll.inner)
            body.grid(row=2 * gi + 1, column=0, sticky="ew")
            body.columnconfigure(0, minsize=190)
            rows = []
            for r, f in enumerate(x for x in fields if x.group == title):
                row = FieldRow(self, body, r, f)
                row.set(self.defaults.get(f.dest, f.default))
                self.rows[f.dest] = row
                rows.append(row)
            head.bind("<Button-1>", lambda _e, t=title: self._toggle_group(t))
            self.groups.append((title, head, body, rows))
        self._building = False
        self.apply_filter()

    def _toggle_group(self, title):
        self.collapsed ^= {title}
        self.apply_filter()

    def _collapse_all(self, collapse: bool):
        self.collapsed = {g[0] for g in self.groups} if collapse else set()
        self.apply_filter()

    def apply_filter(self):
        needle = self.find_var.get().strip().lower() if hasattr(self, "find_var") else ""
        only = self.only_changed_var.get() if hasattr(self, "only_changed_var") else False
        changed = set(self._changed_texts())
        for title, head, body, rows in self.groups:
            visible = [r for r in rows if r.matches(needle) and (not only or r.f.dest in changed)]
            n_changed = sum(r.f.dest in changed for r in rows)
            searching = bool(needle) or only
            open_ = searching or title not in self.collapsed
            head.configure(text=f"{'▾' if open_ else '▸'} {title}" + (f"   ({n_changed} changed)" if n_changed else ""))
            for r in rows:
                for w in r.widgets:
                    (w.grid if r in visible else w.grid_remove)()
            show_group = bool(visible) or not searching
            (head.grid if show_group else head.grid_remove)()
            (body.grid if (open_ and visible) else body.grid_remove)()

    def dataset_choices(self):
        row = self.rows.get("data_root")
        return M.dataset_folders(row.text() if row else "data")

    def reset_all(self):
        self._building = True
        for dest, row in self.rows.items():
            row.reset()
        self._building = False
        self.changed()

    # ================================================================== values / command
    def values(self):
        values, errors = {}, {}
        for dest, row in self.rows.items():
            v, err = row.value()
            if err:
                errors[dest] = err
            else:
                values[dest] = v
        return values, errors

    def _changed_texts(self) -> Dict[str, object]:
        out = {}
        for dest, row in self.rows.items():
            v, err = row.value()
            if err or M._differs(v, row.default()):
                out[dest] = row.text()
        return out

    def changed(self):
        if self._building:
            return
        if self._job is not None:
            self.after_cancel(self._job)
        self._job = self.after(120, self._update)

    def _argv(self):
        values, errors = self.values()
        argv = M.build_argv(self.trainer, values, config=self.config, target=self.target_var.get(),
                            include_unchanged=self.unchanged_var.get())
        return argv, values, errors

    def _update(self):
        self._job = None
        argv, values, errors = self._argv()
        target = self.target_var.get()
        n_changed = 0
        for dest, row in self.rows.items():
            v = values.get(dest)
            changed = dest not in errors and M._differs(v, row.default())
            n_changed += changed or dest in errors
            missing = row.f.required and dest not in self.config_keys and v in (None, "")
            row.refresh(errors.get(dest), changed, missing)
        self.summary_var.set(f"{n_changed} changed · {len(self.rows)} flags")
        text = M.format_command(self.trainer, argv, target=target, shell=self.shell_var.get(),
                                python=self.python_var.get().strip() or "python",
                                multiline=self.multiline_var.get(), cd=self.cd_var.get(),
                                repo=self.colab_repo_var.get().strip() or None if target == "colab" else None)
        self.cmd_text.configure(state="normal")
        self.cmd_text.delete("1.0", "end")
        self.cmd_text.insert("1.0", text)
        self.cmd_text.configure(state="disabled")
        stuck = [] if errors else M.flags_stuck_on(self.trainer, values, self.config)
        for dest in stuck:
            self.rows[dest].hint.configure(text="the config turns this on; a command line can't turn it off",
                                           style="ErrorHint.TLabel")
        if errors:
            dest, err = next(iter(errors.items()))
            problem = f"--{dest}: {err}"
        else:
            problem = M.check(self.trainer, argv)
        if problem:
            self.status_var.set(f"✗ {problem}")
            self.status.configure(foreground=ERROR)
        elif stuck:
            names = ", ".join("--" + d for d in stuck)
            self.status_var.set(f"⚠ {names} stays on: the config switches it on and a command line can only switch "
                                "flags on. Use “Save as config…” to make a config without it.")
            self.status.configure(foreground=WARN)
        else:
            where = "on Colab" if target == "colab" else "locally"
            self.status_var.set(f"✓ Valid for {self.trainer.label} (checked with its own parser) · ready to run {where}")
            self.status.configure(foreground=OK)
        self.apply_filter()
        self._save_state_soon()

    def command_text(self):
        return self.cmd_text.get("1.0", "end-1c")

    def copy(self):
        self.clipboard_clear()
        self.clipboard_append(self.command_text())
        self.status_var.set("Copied to the clipboard.")
        self.status.configure(foreground=OK)

    def save_command(self):
        target = self.target_var.get()
        ext = {"powershell": ".ps1", "cmd": ".bat", "bash": ".sh"}[self.shell_var.get()] if target == "local" else ".txt"
        path = filedialog.asksaveasfilename(initialdir=str(M.REPO_ROOT / "scripts"), defaultextension=ext,
                                            filetypes=[("Script", f"*{ext}"), ("All files", "*.*")])
        if path:
            text = self.command_text()
            if ext == ".bat":
                text = "@echo off\n" + text + "pause\n"
            with open(path, "w", encoding="utf-8", newline="\r\n" if ext in (".bat", ".ps1") else "\n") as fh:
                fh.write(text)
            self.status_var.set(f"Saved {path}")

    def run_local(self):
        argv, _values, errors = self._argv()
        problem = next(iter(errors.values()), None) or M.check(self.trainer, argv)
        stuck = [] if problem else M.flags_stuck_on(self.trainer, _values, self.config)
        if stuck:
            problem = f"{', '.join('--' + d for d in stuck)} will still be on (set by the config)."
        if problem and not messagebox.askyesno(APP_NAME, f"The trainer will reject this command:\n\n{problem}\n\nRun anyway?"):
            return
        shell = self.shell_var.get()
        python = self.python_var.get().strip() or "python"
        line = M.one_line(self.trainer, argv, shell if shell != "bash" else "powershell", python)
        try:
            if os.name == "nt":
                cmd = ["powershell", "-NoExit", "-Command", line] if shell != "cmd" else ["cmd", "/k", line]
                subprocess.Popen(cmd, cwd=str(M.REPO_ROOT), creationflags=subprocess.CREATE_NEW_CONSOLE)
            else:
                line = M.one_line(self.trainer, argv, "bash", python)
                subprocess.Popen(["x-terminal-emulator", "-e", "bash", "-c", line + "; exec bash"], cwd=str(M.REPO_ROOT))
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"Could not open a terminal:\n\n{exc}")
            return
        self.status_var.set("Started in a new terminal window.")
        self.status.configure(foreground=OK)

    def pick_python(self):
        path = filedialog.askopenfilename(title="Python executable",
                                          filetypes=[("Python", "python*.exe python*"), ("All files", "*.*")])
        if path:
            self.python_var.set(path)

    def _on_target(self, save=True):
        colab = self.target_var.get() == "colab"
        for frame in (self.local_opts, self.colab_opts, self.common_opts):
            frame.pack_forget()
        (self.colab_opts if colab else self.local_opts).pack(side="left")
        self.common_opts.pack(side="left")
        self.run_btn.configure(state="disabled" if colab else "normal")
        host = self.rows.get("host") if hasattr(self, "rows") else None
        if host is not None:  # --host follows the target
            host.var.set("colab" if colab else host.default())
            host.widget.configure(state="disabled" if colab else "readonly")
        if save:
            self.changed()

    # ================================================================== state
    def _remember_trainer(self):
        per = self.state_data.setdefault("per_trainer", {})
        texts = self._changed_texts()
        texts.pop("host", None)
        per[self.trainer.key] = {"config": self.config, "values": texts}

    def _save_state_soon(self):
        if getattr(self, "_state_job", None) is not None:
            self.after_cancel(self._state_job)
        self._state_job = self.after(800, self._save_state)

    def _save_state(self):
        self._state_job = None
        self._remember_trainer()
        self.state_data.update({
            "trainer": self.trainer.key, "target": self.target_var.get(), "shell": self.shell_var.get(),
            "python": self.python_var.get(), "colab_repo": self.colab_repo_var.get(), "cd": self.cd_var.get(),
            "multiline": self.multiline_var.get(), "include_unchanged": self.unchanged_var.get(),
            "collapsed": sorted(self.collapsed),
        })
        try:
            os.makedirs(os.path.dirname(M.state_path()), exist_ok=True)
            with open(M.state_path(), "w", encoding="utf-8") as fh:
                json.dump(self.state_data, fh, indent=1)
        except OSError:
            pass

    @staticmethod
    def _load_state() -> dict:
        try:
            with open(M.state_path(), encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _on_close(self):
        self._save_state()
        self.destroy()


def main():
    app = LauncherApp()
    app.mainloop()


if __name__ == "__main__":
    sys.exit(main())
