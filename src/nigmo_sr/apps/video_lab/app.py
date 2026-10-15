"""Video Script Lab: design video degradation presets.

Like Image Script Lab, but the script works on a clip (``clip = src_clip`` ...
``out_clip = clip``): every image filter is applied per frame, and the
"Temporal" filters (micro shimmer, MPEG-2) work across frames. A segment of the
source video is loaded, processed in the background, and can be scrubbed or
played back. Launch with ``python -m nigmo_sr.apps.video_lab`` or the
"Video Script Lab.pyw" launcher in the repo root.
"""
import ast
import os
import queue
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from ...vsr.degradation.clip import Clip, RenderCancelled, frame_executor
from ...vsr.degradation.filter_specs import TEMPORAL_SPECS, VIDEO_GROUPS, video_specs_in_group
from ...vsr.degradation.presets import lab_scripts_path, training_presets_path
from ..degrade_lab.chain import Chain, FilterBlock, parse_script, to_script
from ..degrade_lab.controls_panel import ControlsPanel
from ..degrade_lab.preset_store import BUILTIN_PRESETS, _read_literal_mapping, _write_all_presets
from ..degrade_lab.preview import StepCache, linear_steps
from ..degrade_lab.script_compiler import format_degrade_preset_entry, upsert_degrade_preset
from ..degrade_lab.viewport import ImageViewport
from .dialect import VIDEO, image_script_to_video
from .export import chain_to_steps
from .sandbox import run_video_script, run_video_step
from .video_io import VIDEO_TYPES, probe, read_segment, save_frames, save_video

APP_NAME = "Video Script Lab"
LAB_SCRIPTS_FILE = lab_scripts_path()
DEFAULT_SCRIPT = """# `src_clip` is the loaded segment (a list of frames); assign the result to `out_clip`.
# Every image filter works on clips (applied to each frame); Add Filter > Temporal
# has filters that work across frames (micro shimmer, MPEG-2).
clip = src_clip

out_clip = clip
"""
TEMPORAL_KEYS = {s.key for s in TEMPORAL_SPECS}
SCALES = {"100%": 1.0, "75%": 0.75, "50%": 0.5, "25%": 0.25}


class VideoApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_NAME)
        self.geometry("1560x940")
        self.minsize(1150, 720)

        self.info = None
        self.src_clip = None
        self.out_clip = None
        self.frame_idx = 0
        self._out_size = None
        self._playing = False
        self._play_job = None

        self.chain = Chain(dialect=VIDEO)
        self._chain_script = None
        self._last_set_script = None
        self._reparse_job = None
        self._render_job = None
        self._render_busy = False
        self._render_pending = False
        self._render_queue = queue.Queue()
        self._render_id = 0                 # job id; messages from older jobs are ignored
        self._render_cancel = None          # threading.Event of the running job
        self._preview_frame = None          # (index, image): the viewed frame, rendered ahead of the rest
        self._last_preview_error = None
        self._step_cache = StepCache(max_items=12, run_step=run_video_step)
        # Frames of a segment are rendered in parallel (identical results, ~4-9x faster).
        self._frame_pool = ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4),
                                              thread_name_prefix="frames")
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self.user_presets = self._load_user_presets()
        self._build_ui()
        self._bind_shortcuts()
        self._refresh_preset_menu()
        self._load_script(DEFAULT_SCRIPT)
        self.status_var.set("Open a video or a folder of frames to start.")

    # ================================================================== UI
    def _build_ui(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        top = ttk.Frame(self, padding=(8, 8, 8, 2))
        top.grid(row=0, column=0, sticky="ew")
        ttk.Button(top, text="Open Video", command=self.open_video).pack(side="left", padx=(0, 6))
        ttk.Button(top, text="Open Frames Folder", command=self.open_frames).pack(side="left", padx=(0, 6))
        save = ttk.Menubutton(top, text="Save Output")
        save_menu = tk.Menu(save, tearoff=False)
        save_menu.add_command(label="Lossless video (.mkv / .avi)...", command=self.save_output_video)
        save_menu.add_command(label="PNG frames folder...", command=self.save_output_frames)
        save["menu"] = save_menu
        save.pack(side="left", padx=(0, 12))
        add = ttk.Menubutton(top, text="Add Filter")
        add["menu"] = self._build_add_menu(add)
        add.pack(side="left", padx=(0, 6))
        self.run_btn = ttk.Button(top, text="Run (F5)", command=self.run_script)
        self.run_btn.pack(side="left", padx=(0, 12))
        ttk.Label(top, text="Presets:").pack(side="left", padx=(0, 4))
        self.preset_var = tk.StringVar(value="Choose preset")
        self.preset_combo = ttk.Combobox(top, textvariable=self.preset_var, state="readonly", width=28)
        self.preset_combo.pack(side="left", padx=(0, 6))
        self.preset_combo.bind("<<ComboboxSelected>>", self.on_preset_selected)
        ttk.Button(top, text="Save Preset", command=self.save_preset).pack(side="left", padx=(0, 6))
        ttk.Button(top, text="Delete Preset", command=self.delete_preset).pack(side="left", padx=(0, 6))
        ttk.Button(top, text="Import Image Preset...", command=self.import_image_preset).pack(side="left", padx=(0, 6))
        ttk.Button(top, text="Export → video training presets", command=self.export_preset).pack(side="left", padx=(0, 12))
        self.live_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Live preview", variable=self.live_var,
                        command=lambda: self.live_var.get() and self.request_render()).pack(side="left")

        seg = ttk.Frame(self, padding=(8, 2, 8, 4))
        seg.grid(row=1, column=0, sticky="ew")
        ttk.Label(seg, text="Segment start").pack(side="left")
        self.start_var = tk.IntVar(value=0)
        ttk.Spinbox(seg, from_=0, to=10_000_000, textvariable=self.start_var, width=8).pack(side="left", padx=(4, 10))
        ttk.Label(seg, text="frames").pack(side="left")
        self.len_var = tk.IntVar(value=24)
        ttk.Spinbox(seg, from_=3, to=600, textvariable=self.len_var, width=5).pack(side="left", padx=(4, 10))
        ttk.Label(seg, text="preview scale").pack(side="left")
        self.scale_var = tk.StringVar(value="100%")
        ttk.Combobox(seg, textvariable=self.scale_var, values=list(SCALES), state="readonly", width=6).pack(side="left", padx=(4, 10))
        ttk.Button(seg, text="Load Segment", command=self.load_segment).pack(side="left", padx=(0, 12))
        self.source_var = tk.StringVar(value="No source loaded")
        ttk.Label(seg, textvariable=self.source_var, foreground="#555").pack(side="left")

        content = ttk.Panedwindow(self, orient="horizontal")
        content.grid(row=2, column=0, sticky="nsew", padx=8, pady=4)

        editor = ttk.Frame(content)
        editor.columnconfigure(0, weight=1)
        editor.rowconfigure(1, weight=1)
        content.add(editor, weight=1)
        ttk.Label(editor, text="Filter Chain", font=("TkDefaultFont", 10, "bold")).grid(row=0, column=0, sticky="w")
        self.notebook = ttk.Notebook(editor)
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
        ys = ttk.Scrollbar(script_tab, orient="vertical", command=self.script_text.yview)
        ys.grid(row=0, column=1, sticky="ns")
        xs = ttk.Scrollbar(script_tab, orient="horizontal", command=self.script_text.xview)
        xs.grid(row=1, column=0, sticky="ew")
        self.script_text.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        ttk.Label(editor, text="Image filters apply to every frame; Temporal filters work across frames.",
                  padding=(0, 6, 0, 0)).grid(row=2, column=0, sticky="w")

        right = ttk.Panedwindow(content, orient="vertical")
        content.add(right, weight=2)
        viewer = ttk.Frame(right)
        viewer.columnconfigure(0, weight=1)
        viewer.rowconfigure(0, weight=1)
        right.add(viewer, weight=4)
        previews = ttk.Panedwindow(viewer, orient="horizontal")
        previews.grid(row=0, column=0, sticky="nsew")
        self.src_view = ImageViewport(previews, title="Source")
        self.out_view = ImageViewport(previews, title="Processed Output")
        previews.add(self.src_view, weight=1)
        previews.add(self.out_view, weight=1)

        transport = ttk.Frame(viewer, padding=(0, 6, 0, 0))
        transport.grid(row=1, column=0, sticky="ew")
        transport.columnconfigure(3, weight=1)
        ttk.Button(transport, text="◀", width=3, command=lambda: self.step_frame(-1)).grid(row=0, column=0)
        self.play_btn = ttk.Button(transport, text="▶ Play", width=8, command=self.toggle_play)
        self.play_btn.grid(row=0, column=1, padx=4)
        ttk.Button(transport, text="▶", width=3, command=lambda: self.step_frame(1)).grid(row=0, column=2)
        self.frame_scale = ttk.Scale(transport, from_=0, to=1, command=self._on_scrub)
        self.frame_scale.grid(row=0, column=3, sticky="ew", padx=8)
        self.frame_var = tk.StringVar(value="frame - / -")
        ttk.Label(transport, textvariable=self.frame_var, width=26).grid(row=0, column=4)

        log_frame = ttk.Frame(right)
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(1, weight=1)
        right.add(log_frame, weight=1)
        head = ttk.Frame(log_frame)
        head.grid(row=0, column=0, sticky="ew")
        ttk.Label(head, text="Console / Errors", font=("TkDefaultFont", 10, "bold")).pack(side="left")
        ttk.Button(head, text="Clear Log", command=self.clear_log).pack(side="right")
        self.log_text = tk.Text(log_frame, height=8, wrap="word", font=("Consolas", 10), state="disabled")
        self.log_text.grid(row=1, column=0, sticky="nsew", pady=(4, 0))

        self.status_var = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.status_var, padding=(8, 4)).grid(row=3, column=0, sticky="ew")

    def _bind_shortcuts(self):
        self.bind("<F5>", lambda _e: self.run_script())
        self.bind("<Control-Return>", lambda _e: self.run_script())
        self.bind_all("<space>", self._space, add="+")

    def _space(self, event):
        if event.widget is self.script_text or isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Spinbox, ttk.Combobox)):
            return None
        self.toggle_play()
        return "break"

    def _build_add_menu(self, parent):
        menu = tk.Menu(parent, tearoff=False)
        for group in VIDEO_GROUPS:
            sub = tk.Menu(menu, tearoff=False)
            for spec in video_specs_in_group(group):
                sub.add_command(label=spec.label, command=lambda k=spec.key: self.add_filter(k))
            if group == "Temporal":
                menu.add_separator()
            menu.add_cascade(label=group, menu=sub)
        return menu

    # ================================================================== source
    def open_video(self):
        path = filedialog.askopenfilename(title="Open video", filetypes=VIDEO_TYPES)
        if path:
            self._open_source(path)

    def open_frames(self):
        path = filedialog.askdirectory(title="Open a folder of frames")
        if path:
            self._open_source(path)

    def _open_source(self, path):
        try:
            self.info = probe(path)
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"Could not open source.\n\n{exc}")
            return
        self.source_var.set(self.info.describe())
        self.start_var.set(0)
        self.log(f"Opened: {path}\n")
        self.load_segment()

    def load_segment(self):
        if self.info is None:
            return
        self.stop_play()
        start, count = max(0, int(self.start_var.get())), max(3, int(self.len_var.get()))
        scale = SCALES.get(self.scale_var.get(), 1.0)
        try:
            frames = read_segment(self.info, start, count, scale)
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"Could not read frames.\n\n{exc}")
            return
        if not frames:
            messagebox.showinfo(APP_NAME, "No frames in that range.")
            return
        self.src_clip, self.out_clip, self._preview_frame = frames, None, None
        # A new cache, not clear(): a render of the old segment may still be finishing and would
        # write into it, keyed by an id() that a later segment could reuse.
        self._step_cache = StepCache(max_items=12, run_step=run_video_step)
        self.frame_scale.configure(to=max(1, len(frames) - 1))
        self.frame_idx = 0
        self.show_frame(0, fit=True)
        self.status_var.set(f"Loaded {len(frames)} frames ({frames[0].size[0]}x{frames[0].size[1]}) from frame {start}.")
        self.request_render()

    # ================================================================== frames / playback
    def show_frame(self, i, fit=False):
        if not self.src_clip:
            return
        i = max(0, min(int(i), len(self.src_clip) - 1))
        self.frame_idx = i
        self.src_view.set_image(self.src_clip[i], preserve_view=not fit)
        frame = None
        if self._preview_frame is not None and self._preview_frame[0] == i:
            frame = self._preview_frame[1]
        elif self.out_clip:
            frame = self.out_clip[min(i, len(self.out_clip) - 1)]
        if frame is not None:
            refit = fit or frame.size != self._out_size  # e.g. a resize was added: fit the new size
            self._out_size = frame.size
            self.out_view.set_image(frame, preserve_view=not refit)
        first = int(self.start_var.get())
        self.frame_var.set(f"frame {i + 1} / {len(self.src_clip)}   (source #{first + i})")
        if abs(float(self.frame_scale.get()) - i) > 0.5:
            self.frame_scale.set(i)

    def _on_scrub(self, value):
        i = int(round(float(value)))
        if i != self.frame_idx:
            self.show_frame(i)

    def step_frame(self, delta):
        self.stop_play()
        self.show_frame(self.frame_idx + delta)

    def toggle_play(self):
        if self._playing:
            self.stop_play()
        elif self.src_clip:
            self._playing = True
            self.play_btn.configure(text="❚❚ Pause")
            self._tick()

    def stop_play(self):
        self._playing = False
        if self._play_job is not None:
            self.after_cancel(self._play_job)
            self._play_job = None
        self.play_btn.configure(text="▶ Play")

    def _tick(self):
        if not self._playing or not self.src_clip:
            return
        self.show_frame((self.frame_idx + 1) % len(self.src_clip))
        fps = self.info.fps if self.info else 25.0
        self._play_job = self.after(max(10, int(1000 / fps)), self._tick)

    # ================================================================== script <-> controls
    def _script(self):
        return self.script_text.get("1.0", "end-1c")

    def _set_script_text(self, text):
        if text == self._script():
            return
        self._last_set_script = text
        self.script_text.edit_separator()
        self.script_text.delete("1.0", "end")
        self.script_text.insert("1.0", text)
        self.script_text.edit_separator()

    def _load_script(self, text):
        self._set_script_text(text)
        self.script_text.edit_reset()
        self._reparse_from_script(fresh=True)
        self.request_render()

    def _reparse_from_script(self, fresh=False):
        self._reparse_job = None
        try:
            chain = parse_script(self._script(), VIDEO)
        except SyntaxError as exc:
            self.controls.show_error(f"The script has a syntax error on line {exc.lineno}: {exc.msg}. "
                                     "Controls are paused until it's fixed in the Script tab.")
            return
        previous = None if fresh else self.chain
        self.chain = chain
        self._chain_script = self._script()
        self.controls.set_chain(chain, keep_layout_from=previous)

    def on_script_modified(self, _event=None):
        if not self.script_text.edit_modified():
            return
        self.script_text.edit_modified(False)
        if self._script() == self._last_set_script:
            return
        if self._reparse_job is not None:
            self.after_cancel(self._reparse_job)
        self._reparse_job = self.after(400, self._reparse_from_script)
        self.request_render(delay_ms=600)

    def _on_tab_changed(self, _event=None):
        if self._reparse_job is not None:
            self.after_cancel(self._reparse_job)
            self._reparse_from_script()

    def on_controls_change(self, kind):
        text = to_script(self.chain)
        self._set_script_text(text)
        self._chain_script = text
        self.request_render(delay_ms=0 if kind == "param" else 30)

    def add_filter(self, spec_key):
        if self.controls.locked:
            messagebox.showinfo(APP_NAME, "Fix the syntax error in the Script tab first.")
            return
        overrides = None
        if spec_key == "resize" and self.src_clip:
            w, h = self.src_clip[0].size
            overrides = {"width": max(2, w // 2), "height": max(2, h // 2)}
        block = self.chain.add_filter(spec_key, overrides)
        self.controls.rebuild()
        self.notebook.select(self.controls)
        self.controls.scroll_to_end()
        self.on_controls_change("structure")
        self.status_var.set(f"Added {block.spec.label}.")

    # ================================================================== rendering
    def run_script(self):
        if not self.src_clip:
            messagebox.showinfo(APP_NAME, "Open a video or frames folder first.")
            return
        self._last_preview_error = None
        self.request_render(delay_ms=0, verbose=True)

    def request_render(self, delay_ms=80, verbose=False):
        if not self.src_clip or (not verbose and not self.live_var.get()):
            return
        if self._render_job is not None:
            self.after_cancel(self._render_job)
        self._render_job = self.after(delay_ms, lambda: self._start_render(verbose))

    def _start_render(self, verbose=False):
        self._render_job = None
        if not self.src_clip:
            return
        if self._render_busy:
            # Stop the running render at its next frame instead of waiting for it to finish.
            self._render_pending = True
            if self._render_cancel is not None:
                self._render_cancel.set()
            return
        script = self._script()
        steps = temporal = None
        if not self.controls.locked and self.chain.is_linear and script == self._chain_script:
            steps = linear_steps(self.chain)
            temporal = [b.spec_key in TEMPORAL_KEYS for b in self.chain.blocks
                        if isinstance(b, FilterBlock) and b.enabled]
        src, cache, pool, idx = self.src_clip, self._step_cache, self._frame_pool, self.frame_idx
        self._render_id += 1
        job, cancel = self._render_id, threading.Event()
        self._render_cancel = cancel
        self._render_busy = True
        self.status_var.set(f"Rendering {len(src)} frames...")
        put = self._render_queue.put

        def viewed_frame_first(base, rest):
            # The frame on screen through the remaining (per-frame) steps, as one pool task
            # running alongside the full render: it shows up after about one frame's work.
            t0 = time.perf_counter()
            with frame_executor(None, cancel.is_set):
                img = Clip([base[idx]])
                for expr in rest:
                    img = run_video_step(img, expr)
            put(("frame", job, (idx, img[0]), time.perf_counter() - t0, verbose))

        def work():
            t0 = time.perf_counter()
            try:
                with frame_executor(pool, cancel.is_set):
                    if steps is not None:
                        done, base = cache.longest_prefix(src, steps)
                        rest = steps[done:]
                        if rest and len(src) > 1 and not any(temporal[done:]) and 0 <= idx < len(base):
                            pool.submit(viewed_frame_first, base, rest)
                        out, _ = cache.render(src, steps)
                        captured = ""
                    else:
                        out, captured = run_video_script(src, script)
                put(("done", job, (out, captured, None), time.perf_counter() - t0, verbose))
            except RenderCancelled:
                put(("cancelled", job, None, time.perf_counter() - t0, verbose))
            except Exception:
                put(("done", job, (None, "", traceback.format_exc()), time.perf_counter() - t0, verbose))

        threading.Thread(target=work, daemon=True).start()
        self.after(20, self._poll_render)

    def _poll_render(self):
        while True:
            try:
                kind, job, payload, seconds, verbose = self._render_queue.get_nowait()
            except queue.Empty:
                break
            if job != self._render_id:
                continue  # a superseded job's leftovers (e.g. its early frame)
            if kind == "frame":
                if self._render_busy:
                    self._preview_frame = payload
                    if payload[0] == self.frame_idx:
                        self.show_frame(self.frame_idx)
                    self.status_var.set(f"Frame {payload[0] + 1} ready in {seconds * 1000:.0f} ms; "
                                        f"rendering the other {len(self.src_clip) - 1}...")
                continue
            self._render_busy = False
            self._render_cancel = None
            if kind == "done":
                self._finish_render(*payload, seconds, verbose)
            if self._render_pending:
                self._render_pending = False
                self._render_job = self.after(1, lambda: self._start_render(verbose))
            return
        if self._render_busy:
            self.after(20, self._poll_render)

    def _finish_render(self, out, captured, error, seconds, verbose):
        if error is None:
            self.out_clip = out
            self._preview_frame = None
            self.show_frame(self.frame_idx)
            if len(out) != len(self.src_clip):
                self.log(f"[note] output has {len(out)} frames for {len(self.src_clip)} source frames.\n")
            self.status_var.set(f"Preview: {len(out)} frames rendered in {seconds * 1000:.0f} ms "
                                f"({seconds * 1000 / max(1, len(out)):.0f} ms/frame).")
            self._last_preview_error = None
            if captured.strip():
                self.log(captured)
            if verbose:
                self.log("[OK] Script executed successfully.\n")
        else:
            self._preview_frame = None
            self.status_var.set(f"Script failed: {error.strip().splitlines()[-1]}")
            if verbose or error != self._last_preview_error:
                self.log("[ERROR] Script failed.\n" + error + "\n")
            self._last_preview_error = error

    def _on_close(self):
        if self._render_cancel is not None:
            self._render_cancel.set()
        self._frame_pool.shutdown(wait=False, cancel_futures=True)
        self.destroy()

    # ================================================================== presets
    def _load_user_presets(self):
        try:
            return _read_literal_mapping(LAB_SCRIPTS_FILE, "APP_PRESETS")
        except Exception as exc:
            message = f"Could not read {LAB_SCRIPTS_FILE.name}: {exc}"
            self.after(0, lambda: messagebox.showwarning(APP_NAME, message))
            return {}

    def _refresh_preset_menu(self):
        self.preset_combo["values"] = sorted(self.user_presets, key=str.casefold) or ["Choose preset"]
        self.preset_var.set("Choose preset")

    def on_preset_selected(self, _event=None):
        name = self.preset_var.get()
        if name in self.user_presets:
            self._load_script(self.user_presets[name])
            self.status_var.set(f"Loaded preset: {name}")

    def _ask_name(self, title, initial=""):
        dialog = tk.Toplevel(self)
        dialog.title(title)
        dialog.transient(self)
        dialog.grab_set()
        dialog.resizable(False, False)
        var = tk.StringVar(value=initial)
        ttk.Label(dialog, text="Name:").grid(row=0, column=0, padx=10, pady=(10, 4), sticky="w")
        entry = ttk.Entry(dialog, textvariable=var, width=36)
        entry.grid(row=1, column=0, padx=10, pady=4)
        entry.focus_set()
        result = {}

        def ok(_e=None):
            result["name"] = var.get().strip()
            dialog.destroy()

        entry.bind("<Return>", ok)
        btns = ttk.Frame(dialog)
        btns.grid(row=2, column=0, padx=10, pady=10, sticky="e")
        ttk.Button(btns, text="Cancel", command=dialog.destroy).pack(side="right")
        ttk.Button(btns, text="OK", command=ok).pack(side="right", padx=(0, 6))
        self.wait_window(dialog)
        return result.get("name")

    def save_preset(self):
        script = self._script().strip()
        if not script:
            return
        current = self.preset_var.get()
        name = self._ask_name("Save Video Preset", current if current in self.user_presets else "")
        if not name:
            return
        self.user_presets[name] = script + "\n"
        _write_all_presets(LAB_SCRIPTS_FILE, self.user_presets, app_name=APP_NAME)
        self._refresh_preset_menu()
        self.preset_var.set(name)
        self.status_var.set(f"Saved preset: {name}")

    def delete_preset(self):
        name = self.preset_var.get()
        if name in self.user_presets and messagebox.askyesno(APP_NAME, f"Delete preset '{name}'?"):
            self.user_presets.pop(name)
            _write_all_presets(LAB_SCRIPTS_FILE, self.user_presets, app_name=APP_NAME)
            self._refresh_preset_menu()

    def import_image_preset(self):
        from ...sisr.degradation.presets import lab_scripts_path as image_lab_path
        try:
            image_presets = {**BUILTIN_PRESETS, **_read_literal_mapping(image_lab_path(), "APP_PRESETS")}
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"Could not read image presets.\n\n{exc}")
            return
        dialog = tk.Toplevel(self)
        dialog.title("Import Image Preset")
        dialog.transient(self)
        dialog.grab_set()
        ttk.Label(dialog, text="Image Script Lab presets (applied to every frame):").pack(padx=10, pady=(10, 4), anchor="w")
        lb = tk.Listbox(dialog, height=16, width=44)
        names = sorted(image_presets, key=str.casefold)
        for n in names:
            lb.insert("end", n)
        lb.pack(padx=10, fill="both", expand=True)

        def ok(_e=None):
            sel = lb.curselection()
            if sel:
                name = names[sel[0]]
                self._load_script(image_script_to_video(image_presets[name]))
                self.preset_var.set("Choose preset")
                self.status_var.set(f"Imported image preset '{name}' (runs on every frame).")
            dialog.destroy()

        lb.bind("<Double-Button-1>", ok)
        btns = ttk.Frame(dialog)
        btns.pack(padx=10, pady=10, anchor="e")
        ttk.Button(btns, text="Cancel", command=dialog.destroy).pack(side="right")
        ttk.Button(btns, text="Import", command=ok).pack(side="right", padx=(0, 6))

    def export_preset(self):
        if self.controls.locked:
            messagebox.showinfo(APP_NAME, "Fix the syntax error in the Script tab first.")
            return
        steps, warnings = chain_to_steps(self.chain)
        if not steps:
            messagebox.showinfo(APP_NAME, "Nothing to export: the chain has no active filters.")
            return
        dialog = tk.Toplevel(self)
        dialog.title("Export to video training presets")
        dialog.transient(self)
        dialog.grab_set()
        dialog.geometry("760x560")
        dialog.columnconfigure(0, weight=1)
        dialog.rowconfigure(5, weight=1)
        name_var = tk.StringVar(value=self.preset_var.get() if self.preset_var.get() in self.user_presets else "new_video_preset")
        desc_var = tk.StringVar(value="Exported from Video Script Lab.")
        target = training_presets_path()
        ttk.Label(dialog, text="Preset name:").grid(row=0, column=0, padx=12, pady=(12, 2), sticky="w")
        ttk.Entry(dialog, textvariable=name_var).grid(row=1, column=0, padx=12, sticky="ew")
        ttk.Label(dialog, text="Description:").grid(row=2, column=0, padx=12, pady=(8, 2), sticky="w")
        ttk.Entry(dialog, textvariable=desc_var).grid(row=3, column=0, padx=12, sticky="ew")
        ttk.Label(dialog, wraplength=720, text=(
            f"Target: {target}\nValues are exported fixed (lo = hi); widen the ranges in the file to randomise. "
            "Parameters are sampled once per training clip.")).grid(row=4, column=0, padx=12, pady=(8, 4), sticky="w")
        preview = tk.Text(dialog, wrap="none", font=("Consolas", 10))
        preview.grid(row=5, column=0, padx=12, sticky="nsew")

        def refresh(*_):
            text = format_degrade_preset_entry(name_var.get().strip() or "new_video_preset", desc_var.get(), steps)
            if warnings:
                text += "\n# Not exported:\n" + "\n".join(f"# - {w}" for w in warnings)
            preview.configure(state="normal")
            preview.delete("1.0", "end")
            preview.insert("1.0", text)
            preview.configure(state="disabled")

        name_var.trace_add("write", refresh)
        desc_var.trace_add("write", refresh)
        refresh()

        def commit():
            name = name_var.get().strip()
            if not name:
                return
            existing = set()
            try:
                tree = ast.parse(Path(target).read_text(encoding="utf-8"))
                for node in tree.body:
                    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PRESETS" for t in node.targets):
                        existing = {k.value for k in node.value.keys if isinstance(k, ast.Constant)}
            except Exception:
                pass
            if name in existing and not messagebox.askyesno(APP_NAME, f"Replace existing preset {name!r}?", parent=dialog):
                return
            action = upsert_degrade_preset(target, name, desc_var.get(), steps)
            self.log(f"Exported video preset {name!r} to {target} ({action}).\n")
            self.status_var.set(f"Exported {name!r} ({action}).")
            dialog.destroy()

        btns = ttk.Frame(dialog)
        btns.grid(row=6, column=0, padx=12, pady=12, sticky="e")
        ttk.Button(btns, text="Cancel", command=dialog.destroy).pack(side="right")
        ttk.Button(btns, text="Export Preset", command=commit).pack(side="right", padx=(0, 6))

    # ================================================================== output
    def save_output_video(self):
        if not self.out_clip:
            messagebox.showinfo(APP_NAME, "Nothing rendered yet.")
            return
        path = filedialog.asksaveasfilename(title="Save processed segment", defaultextension=".mkv",
                                            filetypes=[("Lossless FFV1 (.mkv)", "*.mkv"), ("Lossless UTVideo (.avi)", "*.avi")])
        if path:
            try:
                save_video(self.out_clip, path, fps=self.info.fps if self.info else 25.0)
                self.log(f"Saved {len(self.out_clip)} frames to {path}\n")
            except Exception as exc:
                messagebox.showerror(APP_NAME, f"Could not save video.\n\n{exc}")

    def save_output_frames(self):
        if not self.out_clip:
            messagebox.showinfo(APP_NAME, "Nothing rendered yet.")
            return
        folder = filedialog.askdirectory(title="Folder for PNG frames")
        if folder:
            n = save_frames(self.out_clip, folder)
            self.log(f"Saved {n} PNG frames to {folder}\n")

    def clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def log(self, text):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")


def main():
    VideoApp().mainloop()
