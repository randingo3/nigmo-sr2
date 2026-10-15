"""Image Script Lab: a Tk app for designing degradation filter stacks.

Launch with ``python -m nigmo_sr.apps.degrade_lab`` (or ``nigmo-degrade-lab``).
"""
import ast
import json
import queue
import threading
import time
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image

from ...sisr.degradation.filter_specs import GROUPS, specs_in_group
from .chain import Chain, parse_script, to_script
from .controls_panel import ControlsPanel
from .preview import StepCache, linear_steps
from .preset_store import (
    ALL_PRESETS_FILE,
    BUILTIN_PRESETS,
    CONFIG_DIR,
    DEFAULT_DEGRADE_PRESETS_FILE,
    DEFAULT_SCRIPT,
    LEGACY_PRESETS_FILE,
    _read_literal_mapping,
    _write_all_presets,
)
from .sandbox import run_user_script
from .script_compiler import format_degrade_preset_entry, script_to_degrade_steps, upsert_degrade_preset
from .viewport import ImageViewport

APP_NAME = "Image Script Lab"


SUPPORTED_IMAGE_TYPES = [
    ("Images", "*.png *.jpg *.jpeg *.bmp *.gif *.tif *.tiff *.webp"),
    ("All files", "*.*"),
]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_NAME)
        self.geometry("1480x920")
        self.minsize(1100, 700)

        CONFIG_DIR.mkdir(parents=True, exist_ok=True)

        self.src_img = None
        self.out_img = None
        self.current_image_path = None
        self._preset_load_error = None
        self.user_presets = self._load_user_presets()

        self.chain = Chain()
        self._last_set_script = None      # text we wrote ourselves (ignored by the modified handler)
        self._reparse_job = None
        self._render_job = None
        self._render_gen = 0
        self._render_busy = False
        self._render_pending = False
        self._render_queue = queue.Queue()
        self._last_preview_error = None
        self._step_cache = StepCache()   # touched only by the (single) render worker
        self._chain_script = None        # script text that self.chain currently represents

        self._build_ui()
        self._bind_shortcuts()
        self._load_builtin_presets_into_menu()
        self._load_script(DEFAULT_SCRIPT)
        self.status_var.set(f"Ready. Custom presets: {ALL_PRESETS_FILE.name}")
        self._update_run_button_state()
        if self._preset_load_error:
            self.after(0, lambda: messagebox.showwarning(APP_NAME, self._preset_load_error))

    def _build_ui(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        topbar = ttk.Frame(self, padding=(8, 8, 8, 4))
        topbar.grid(row=0, column=0, sticky="ew")
        topbar.columnconfigure(20, weight=1)

        ttk.Button(topbar, text="Open Image", command=self.open_image).grid(row=0, column=0, padx=(0, 6))
        ttk.Button(topbar, text="Save Output", command=self.save_output).grid(row=0, column=1, padx=(0, 12))
        self.add_btn = ttk.Menubutton(topbar, text="Add Filter")
        self.add_btn.grid(row=0, column=2, padx=(0, 6))
        self.add_btn["menu"] = self._build_add_menu(self.add_btn)
        self.run_btn = ttk.Button(topbar, text="Run (F5)", command=self.run_script)
        self.run_btn.grid(row=0, column=3, padx=(0, 12))

        ttk.Label(topbar, text="Presets:").grid(row=0, column=4, padx=(0, 6))
        self.preset_var = tk.StringVar(value="Choose preset")
        self.preset_combo = ttk.Combobox(topbar, textvariable=self.preset_var, state="readonly", width=26)
        self.preset_combo.grid(row=0, column=5, padx=(0, 6))
        self.preset_combo.bind("<<ComboboxSelected>>", self.on_preset_selected)

        ttk.Button(topbar, text="Save Script Preset", command=self.save_preset).grid(row=0, column=6, padx=(0, 6))
        ttk.Button(topbar, text="Delete Preset", command=self.delete_preset).grid(row=0, column=7, padx=(0, 6))
        ttk.Button(
            topbar,
            text="Export Stack → training presets",
            command=self.export_to_degrade_presets,
        ).grid(row=0, column=8, padx=(0, 12))

        self.auto_run_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(topbar, text="Live preview", variable=self.auto_run_var,
                        command=lambda: self.auto_run_var.get() and self.request_render()).grid(row=0, column=9, padx=(0, 12))

        ttk.Button(topbar, text="Copy Output → Source", command=self.copy_output_to_source).grid(row=0, column=10, padx=(0, 6))
        ttk.Button(topbar, text="Swap Views", command=self.swap_views).grid(row=0, column=11, padx=(0, 6))
        ttk.Button(topbar, text="Reset Output", command=self.reset_output).grid(row=0, column=12, padx=(0, 6))

        ttk.Label(topbar, text="Image:").grid(row=0, column=20, sticky="e")
        self.file_label_var = tk.StringVar(value="No file loaded")
        ttk.Label(topbar, textvariable=self.file_label_var, width=48, anchor="e").grid(row=0, column=21, sticky="e")

        content = ttk.Panedwindow(self, orient="horizontal")
        content.grid(row=1, column=0, sticky="nsew", padx=8, pady=4)

        editor_frame = ttk.Frame(content)
        editor_frame.columnconfigure(0, weight=1)
        editor_frame.rowconfigure(1, weight=1)
        content.add(editor_frame, weight=1)

        ttk.Label(editor_frame, text="Filter Chain", font=("TkDefaultFont", 10, "bold")).grid(row=0, column=0, sticky="w")

        self.notebook = ttk.Notebook(editor_frame)
        self.notebook.grid(row=1, column=0, sticky="nsew")
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        self.controls = ControlsPanel(self.notebook, on_change=self.on_controls_change)
        self.notebook.add(self.controls, text="Controls")

        script_tab = ttk.Frame(self.notebook)
        script_tab.columnconfigure(0, weight=1)
        script_tab.rowconfigure(0, weight=1)
        self.notebook.add(script_tab, text="Script")
        self.script_text = tk.Text(script_tab, wrap="none", undo=True, font=("Consolas", 11))
        self.script_text.grid(row=0, column=0, sticky="nsew")
        self.script_text.bind("<<Modified>>", self.on_script_modified)
        x_scroll = ttk.Scrollbar(script_tab, orient="horizontal", command=self.script_text.xview)
        x_scroll.grid(row=1, column=0, sticky="ew")
        y_scroll = ttk.Scrollbar(script_tab, orient="vertical", command=self.script_text.yview)
        y_scroll.grid(row=0, column=1, sticky="ns")
        self.script_text.configure(xscrollcommand=x_scroll.set, yscrollcommand=y_scroll.set)

        helper = ttk.Frame(editor_frame, padding=(0, 6, 0, 0))
        helper.grid(row=2, column=0, sticky="ew")
        ttk.Label(
            helper,
            text="Controls and Script are two views of the same chain; the script is what gets saved.",
        ).pack(anchor="w")

        right = ttk.Panedwindow(content, orient="vertical")
        content.add(right, weight=2)

        previews = ttk.Panedwindow(right, orient="horizontal")
        right.add(previews, weight=4)

        self.src_view = ImageViewport(previews, title="Source")
        self.out_view = ImageViewport(previews, title="Processed Output")
        previews.add(self.src_view, weight=1)
        previews.add(self.out_view, weight=1)

        log_frame = ttk.Frame(right)
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(1, weight=1)
        right.add(log_frame, weight=1)

        header = ttk.Frame(log_frame)
        header.grid(row=0, column=0, sticky="ew")
        ttk.Label(header, text="Console / Errors", font=("TkDefaultFont", 10, "bold")).pack(side="left")
        ttk.Button(header, text="Clear Log", command=self.clear_log).pack(side="right")

        self.log_text = tk.Text(log_frame, height=10, wrap="word", font=("Consolas", 10), state="disabled")
        self.log_text.grid(row=1, column=0, sticky="nsew", pady=(4, 0))
        log_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        log_scroll.grid(row=1, column=1, sticky="ns", pady=(4, 0))
        self.log_text.configure(yscrollcommand=log_scroll.set)

        statusbar = ttk.Frame(self, padding=(8, 4))
        statusbar.grid(row=2, column=0, sticky="ew")
        self.status_var = tk.StringVar(value="")
        ttk.Label(statusbar, textvariable=self.status_var).pack(side="left")


    def _bind_shortcuts(self):
        self.bind("<Control-o>", lambda _e: self.open_image())
        self.bind("<Control-s>", lambda _e: self.save_output())
        self.bind("<Control-Return>", lambda _e: self.run_script())
        self.bind("<F5>", lambda _e: self.run_script())
        self.bind("<F5>", lambda _e: self.run_script())

    def _load_user_presets(self):
        try:
            presets = _read_literal_mapping(ALL_PRESETS_FILE, "APP_PRESETS")
        except Exception as exc:
            self._preset_load_error = f"Could not read {ALL_PRESETS_FILE.name}: {exc}"
            return {}

        # One-time migration from older JSON-backed versions of the app.
        if not presets and not ALL_PRESETS_FILE.exists() and LEGACY_PRESETS_FILE.exists():
            try:
                with open(LEGACY_PRESETS_FILE, "r", encoding="utf-8") as handle:
                    legacy = json.load(handle)
                if isinstance(legacy, dict):
                    presets = {str(k): str(v) for k, v in legacy.items()}
                    _write_all_presets(ALL_PRESETS_FILE, presets)
            except Exception as exc:
                self._preset_load_error = f"Could not migrate legacy presets: {exc}"
        elif not ALL_PRESETS_FILE.exists():
            _write_all_presets(ALL_PRESETS_FILE, {})
        return presets

    def _save_user_presets(self):
        _write_all_presets(ALL_PRESETS_FILE, self.user_presets)

    def _load_builtin_presets_into_menu(self):
        names = list(BUILTIN_PRESETS.keys()) + [f"User: {k}" for k in sorted(self.user_presets.keys())]
        self.preset_combo["values"] = names if names else ["Choose preset"]
        self.preset_var.set("Choose preset")

    def on_preset_selected(self, _event=None):
        name = self.preset_var.get()
        if name in BUILTIN_PRESETS:
            self._load_script(BUILTIN_PRESETS[name])
            self.status_var.set(f"Loaded built-in preset: {name}")
        elif name.startswith("User: "):
            key = name.replace("User: ", "", 1)
            script = self.user_presets.get(key)
            if script is not None:
                self._load_script(script)
                self.status_var.set(f"Loaded user preset: {key}")

    def save_preset(self):
        script = self.script_text.get("1.0", "end-1c").strip()
        if not script:
            messagebox.showinfo(APP_NAME, "There is no script to save.")
            return

        dialog = tk.Toplevel(self)
        dialog.title("Save Script Preset")
        dialog.transient(self)
        dialog.grab_set()
        dialog.resizable(False, False)

        ttk.Label(dialog, text="Preset name:").grid(row=0, column=0, padx=10, pady=(10, 4), sticky="w")
        name_var = tk.StringVar()
        entry = ttk.Entry(dialog, textvariable=name_var, width=32)
        entry.grid(row=1, column=0, padx=10, pady=4, sticky="ew")
        entry.focus_set()

        def commit():
            name = name_var.get().strip()
            if not name:
                messagebox.showerror(APP_NAME, "Preset name cannot be empty.", parent=dialog)
                return
            self.user_presets[name] = script
            self._save_user_presets()
            self._load_builtin_presets_into_menu()
            self.preset_var.set(f"User: {name}")
            self.status_var.set(f"Saved preset: {name}")
            dialog.destroy()

        btns = ttk.Frame(dialog)
        btns.grid(row=2, column=0, padx=10, pady=10, sticky="e")
        ttk.Button(btns, text="Cancel", command=dialog.destroy).pack(side="right")
        ttk.Button(btns, text="Save", command=commit).pack(side="right", padx=(0, 6))

    def export_to_degrade_presets(self):
        script = self.script_text.get("1.0", "end-1c").strip()
        if not script:
            messagebox.showinfo(APP_NAME, "There is no filter stack to export.")
            return

        try:
            steps, warnings = script_to_degrade_steps(script)
        except SyntaxError as exc:
            messagebox.showerror(APP_NAME, f"The filter script has a syntax error.\n\n{exc}")
            return

        if not steps:
            details = "\n".join(warnings) if warnings else "No supported degradation operations were found."
            messagebox.showerror(APP_NAME, f"Nothing could be exported.\n\n{details}")
            return

        dialog = tk.Toplevel(self)
        dialog.title("Export to training presets")
        dialog.transient(self)
        dialog.grab_set()
        dialog.geometry("760x620")
        dialog.minsize(640, 500)
        dialog.columnconfigure(0, weight=1)
        dialog.rowconfigure(7, weight=1)

        selected = self.preset_var.get()
        initial_name = selected.replace("User: ", "", 1) if selected.startswith("User: ") else "new_preset"
        name_var = tk.StringVar(value=initial_name)
        description_var = tk.StringVar(value="Exported from Image Script Lab.")
        path_var = tk.StringVar(value=str(DEFAULT_DEGRADE_PRESETS_FILE))

        ttk.Label(dialog, text="Preset name:").grid(row=0, column=0, padx=12, pady=(12, 4), sticky="w")
        name_entry = ttk.Entry(dialog, textvariable=name_var)
        name_entry.grid(row=1, column=0, padx=12, sticky="ew")

        ttk.Label(dialog, text="Description:").grid(row=2, column=0, padx=12, pady=(10, 4), sticky="w")
        ttk.Entry(dialog, textvariable=description_var).grid(row=3, column=0, padx=12, sticky="ew")

        ttk.Label(dialog, text="Target presets file (sisr/degradation/presets/training.py):").grid(row=4, column=0, padx=12, pady=(10, 4), sticky="w")
        path_row = ttk.Frame(dialog)
        path_row.grid(row=5, column=0, padx=12, sticky="ew")
        path_row.columnconfigure(0, weight=1)
        ttk.Entry(path_row, textvariable=path_var).grid(row=0, column=0, sticky="ew")

        def browse():
            chosen = filedialog.asksaveasfilename(
                parent=dialog,
                title="Choose training presets file",
                initialdir=str(Path(path_var.get()).expanduser().parent),
                initialfile=Path(path_var.get()).name or "training.py",
                defaultextension=".py",
                filetypes=[("Python", "*.py"), ("All files", "*.*")],
            )
            if chosen:
                path_var.set(chosen)

        ttk.Button(path_row, text="Browse…", command=browse).grid(row=0, column=1, padx=(6, 0))

        summary = f"Recognized {len(steps)} step(s). Numeric values are exported as fixed low/high ranges; probability starts at 1.0."
        ttk.Label(dialog, text=summary, wraplength=710).grid(row=6, column=0, padx=12, pady=(10, 4), sticky="w")

        preview_frame = ttk.Frame(dialog)
        preview_frame.grid(row=7, column=0, padx=12, pady=(0, 8), sticky="nsew")
        preview_frame.columnconfigure(0, weight=1)
        preview_frame.rowconfigure(0, weight=1)
        preview = tk.Text(preview_frame, wrap="none", font=("Consolas", 10), state="normal")
        preview.grid(row=0, column=0, sticky="nsew")
        preview_scroll_y = ttk.Scrollbar(preview_frame, orient="vertical", command=preview.yview)
        preview_scroll_y.grid(row=0, column=1, sticky="ns")
        preview_scroll_x = ttk.Scrollbar(preview_frame, orient="horizontal", command=preview.xview)
        preview_scroll_x.grid(row=1, column=0, sticky="ew")
        preview.configure(yscrollcommand=preview_scroll_y.set, xscrollcommand=preview_scroll_x.set)

        def refresh_preview(*_args):
            text = format_degrade_preset_entry(name_var.get().strip() or "new_preset", description_var.get(), steps)
            if warnings:
                text += "\n# Export warnings:\n" + "\n".join(f"# - {item}" for item in warnings)
            preview.configure(state="normal")
            preview.delete("1.0", "end")
            preview.insert("1.0", text)
            preview.configure(state="disabled")

        name_var.trace_add("write", refresh_preview)
        description_var.trace_add("write", refresh_preview)
        refresh_preview()

        buttons = ttk.Frame(dialog)
        buttons.grid(row=8, column=0, padx=12, pady=(0, 12), sticky="e")
        ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side="right")

        def commit():
            name = name_var.get().strip()
            target = Path(path_var.get()).expanduser()
            if not name:
                messagebox.showerror(APP_NAME, "Preset name cannot be empty.", parent=dialog)
                return
            if target.exists():
                try:
                    existing_source = target.read_text(encoding="utf-8")
                    existing_tree = ast.parse(existing_source, filename=str(target))
                    existing_names = set()
                    for node in existing_tree.body:
                        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PRESETS" for t in node.targets) and isinstance(node.value, ast.Dict):
                            for key_node in node.value.keys:
                                if isinstance(key_node, ast.Constant) and isinstance(key_node.value, str):
                                    existing_names.add(key_node.value)
                    if name in existing_names and not messagebox.askyesno(
                        APP_NAME,
                        f"Preset {name!r} already exists. Replace it?",
                        parent=dialog,
                    ):
                        return
                except Exception as exc:
                    messagebox.showerror(APP_NAME, f"Could not inspect target file.\n\n{exc}", parent=dialog)
                    return
            try:
                action = upsert_degrade_preset(target, name, description_var.get(), steps)
            except Exception as exc:
                messagebox.showerror(APP_NAME, f"Could not export preset.\n\n{exc}", parent=dialog)
                return

            self.status_var.set(f"Exported {name!r} to {target.name} ({action}).")
            self.log(f"Exported degradation preset {name!r} to: {target}\n")
            if warnings:
                self.log("Export warnings:\n" + "\n".join(f"  - {item}" for item in warnings) + "\n")
            dialog.destroy()
            messagebox.showinfo(
                APP_NAME,
                f"Preset {name!r} was {action} in:\n{target}\n\n"
                "Edit the duplicated ranges and probability values there as needed.",
            )

        ttk.Button(buttons, text="Export Preset", command=commit).pack(side="right", padx=(0, 6))
        name_entry.focus_set()

    def delete_preset(self):
        name = self.preset_var.get()
        if not name.startswith("User: "):
            messagebox.showinfo(APP_NAME, "Select a saved user preset to delete.")
            return
        key = name.replace("User: ", "", 1)
        if messagebox.askyesno(APP_NAME, f"Delete preset '{key}'?"):
            self.user_presets.pop(key, None)
            self._save_user_presets()
            self._load_builtin_presets_into_menu()
            self.status_var.set(f"Deleted preset: {key}")

    def on_script_modified(self, _event=None):
        if not self.script_text.edit_modified():
            return
        self.script_text.edit_modified(False)
        self._update_run_button_state()
        if self._script() == self._last_set_script:
            return  # our own update from the Controls tab
        # The user typed in the Script tab: refresh the controls (and preview) once they pause.
        if self._reparse_job is not None:
            self.after_cancel(self._reparse_job)
        self._reparse_job = self.after(400, self._reparse_from_script)
        self.request_render(delay_ms=500)

    def _update_run_button_state(self):
        try:
            script = self.script_text.get("1.0", "end-1c").strip()
            self.run_btn.configure(state="normal" if script else "disabled")
        except Exception:
            pass

    def open_image(self):
        path = filedialog.askopenfilename(title="Open image", filetypes=SUPPORTED_IMAGE_TYPES)
        if not path:
            return
        try:
            with Image.open(path) as img:
                self.src_img = img.convert("RGBA") if img.mode in ("P", "LA") else img.copy()
            self.out_img = self.src_img.copy()
            self.current_image_path = path
            self.file_label_var.set(Path(path).name)
            self.src_view.set_image(self.src_img)
            self.out_view.set_image(self.out_img)
            self.status_var.set(f"Opened image: {Path(path).name}")
            self.log(f"Opened: {path}\n")
            self.request_render()
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"Could not open image.\n\n{exc}")

    def save_output(self):
        if self.out_img is None:
            messagebox.showinfo(APP_NAME, "There is no processed output to save yet.")
            return
        initial_name = "output.png"
        if self.current_image_path:
            stem = Path(self.current_image_path).stem
            initial_name = f"{stem}_processed.png"
        path = filedialog.asksaveasfilename(
            title="Save output image",
            defaultextension=".png",
            initialfile=initial_name,
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg"), ("WEBP", "*.webp"), ("TIFF", "*.tif *.tiff")],
        )
        if not path:
            return
        try:
            out = self.out_img
            suffix = Path(path).suffix.lower()
            if suffix in {".jpg", ".jpeg"} and out.mode in ("RGBA", "LA"):
                out = out.convert("RGB")
            out.save(path)
            self.status_var.set(f"Saved output: {Path(path).name}")
            self.log(f"Saved output to: {path}\n")
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"Could not save output.\n\n{exc}")

    def reset_output(self):
        if self.src_img is None:
            return
        self.out_img = self.src_img.copy()
        self.out_view.set_image(self.out_img)
        self.status_var.set("Output reset to source image.")
        self.log("Output reset to source image.\n")

    def copy_output_to_source(self):
        if self.out_img is None:
            return
        self.src_img = self.out_img.copy()
        self.src_view.set_image(self.src_img)
        self.status_var.set("Copied processed output into source image.")
        self.log("Copied processed output into source image.\n")

    def swap_views(self):
        left = self.src_view.original_image
        right = self.out_view.original_image
        if left is None and right is None:
            return
        self.src_view.set_image(right)
        self.out_view.set_image(left)
        self.status_var.set("Swapped source and output preview panes.")
        self.log("Swapped source and output preview panes.\n")

    def clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def log(self, text):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def run_script(self):
        if self.src_img is None:
            messagebox.showinfo(APP_NAME, "Open an image first.")
            return

        script = self.script_text.get("1.0", "end-1c")
        if not script.strip():
            messagebox.showinfo(APP_NAME, "Enter a script first.")
            return

        self._last_preview_error = None
        self.request_render(delay_ms=0, verbose=True)

    def execute_user_script(self, src_img, script):
        return run_user_script(src_img, script)

    # ------------------------------------------------------------------ script <-> controls
    def _script(self) -> str:
        return self.script_text.get("1.0", "end-1c")

    def _set_script_text(self, text: str):
        """Replace the script (one undo step) without triggering a re-parse."""
        if text == self._script():
            return
        self._last_set_script = text
        self.script_text.edit_separator()
        self.script_text.delete("1.0", "end")
        self.script_text.insert("1.0", text)
        self.script_text.edit_separator()

    def _load_script(self, text: str):
        """Load a whole new script (preset, default) and show it in both tabs."""
        self._set_script_text(text)
        self.script_text.edit_reset()
        self._reparse_from_script(fresh=True)
        self.request_render()

    def _reparse_from_script(self, fresh: bool = False):
        self._reparse_job = None
        try:
            chain = parse_script(self._script())
        except SyntaxError as exc:
            self.controls.show_error(
                f"The script has a syntax error on line {exc.lineno}: {exc.msg}. "
                "Controls are paused until it's fixed in the Script tab.")
            return
        previous = None if fresh else self.chain
        self.chain = chain
        self._chain_script = self._script()
        self.controls.set_chain(chain, keep_layout_from=previous)

    def _on_tab_changed(self, _event=None):
        if self._reparse_job is not None:  # switching to Controls right after typing
            self.after_cancel(self._reparse_job)
            self._reparse_from_script()

    def on_controls_change(self, kind: str):
        text = to_script(self.chain)
        self._set_script_text(text)
        self._chain_script = text
        self.request_render(delay_ms=0 if kind == "param" else 30)

    def _build_add_menu(self, parent):
        menu = tk.Menu(parent, tearoff=False)
        for group in GROUPS:
            sub = tk.Menu(menu, tearoff=False)
            for spec in specs_in_group(group):
                sub.add_command(label=spec.label, command=lambda k=spec.key: self.add_filter(k))
            menu.add_cascade(label=group, menu=sub)
        return menu

    def add_filter(self, spec_key: str):
        if self.controls.locked:
            messagebox.showinfo(APP_NAME, "Fix the syntax error in the Script tab first.")
            return
        overrides = None
        if spec_key == "resize" and self.src_img is not None:
            w, h = self.src_img.size
            overrides = {"width": max(1, w // 2), "height": max(1, h // 2)}
        block = self.chain.add_filter(spec_key, overrides)
        self.controls.rebuild()
        self.notebook.select(self.controls)
        self.controls.scroll_to_end()
        self.on_controls_change("structure")
        self.status_var.set(f"Added {block.spec.label}.")

    # ------------------------------------------------------------------ live preview
    def request_render(self, delay_ms: int = 60, verbose: bool = False):
        """Re-render the output soon. Renders run on a worker thread; while one is
        running, only the newest script is rendered next (stale results are dropped)."""
        if self.src_img is None:
            return
        if not verbose and not self.auto_run_var.get():
            return
        if self._render_job is not None:
            self.after_cancel(self._render_job)
        self._render_job = self.after(delay_ms, lambda: self._start_render(verbose))

    def _start_render(self, verbose: bool = False):
        self._render_job = None
        if self.src_img is None:
            return
        if self._render_busy:
            self._render_pending = True
            return
        script = self._script()
        if not script.strip():
            return
        self._render_gen += 1
        gen, src = self._render_gen, self.src_img
        self._render_busy = True
        # Linear chain in sync with the script: re-run only the steps after the change.
        steps = None
        if not self.controls.locked and self.chain.is_linear and script == self._chain_script:
            steps = linear_steps(self.chain)
        cache = self._step_cache

        def work():
            t0 = time.perf_counter()
            try:
                if steps is not None:
                    out, _ran = cache.render(src, steps)
                    captured = ""
                else:
                    out, captured = run_user_script(src, script)
                self._render_queue.put((gen, out, captured, None, time.perf_counter() - t0, verbose))
            except Exception:
                self._render_queue.put((gen, None, "", traceback.format_exc(), time.perf_counter() - t0, verbose))

        threading.Thread(target=work, daemon=True).start()
        self.after(15, self._poll_render)

    def _poll_render(self):
        try:
            gen, out, captured, error, seconds, verbose = self._render_queue.get_nowait()
        except queue.Empty:
            self.after(15, self._poll_render)
            return
        self._render_busy = False
        if self._render_pending:
            # Settings changed while rendering (e.g. a slider being dragged): show this
            # result now so the preview keeps moving, then render the newest settings.
            self._render_pending = False
            self.after(1, lambda: self._start_render(verbose))
        if error is None:
            self.out_img = out
            self.out_view.set_image(out, preserve_view=True)
            self.status_var.set(f"Preview updated in {seconds * 1000:.0f} ms.")
            self._last_preview_error = None
            if captured.strip():
                self.log(captured)
            if verbose:
                self.log("[OK] Script executed successfully.\n")
        else:
            last_line = error.strip().splitlines()[-1]
            self.status_var.set(f"Script failed: {last_line}")
            if verbose or error != self._last_preview_error:
                self.log("[ERROR] Script failed.\n" + error + "\n")
            self._last_preview_error = error


def main():
    app = App()
    app.mainloop()
