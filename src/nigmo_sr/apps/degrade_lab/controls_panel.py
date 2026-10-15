"""Controls tab: the filter chain as collapsible, draggable blocks with sliders.

The panel only edits a ``Chain`` and reports what changed through ``on_change``:

* ``"param"``     a slider / value / choice changed (no widget rebuild needed)
* ``"toggle"``    a block was enabled/disabled
* ``"structure"`` blocks were added, removed, duplicated or reordered

The app turns every change into a new script and a preview render.
"""
import gc
import tkinter as tk
from tkinter import ttk
from typing import Callable, Dict, List, Optional

from .chain import Chain, FilterBlock
from .param_tips import HoverTip, tip_lines

ACCENT = "#2f6feb"
MUTED = "#8a8f98"


def _decimals(step: float) -> int:
    """Decimal places implied by a slider step (0.05 -> 2, 0.1 -> 1, 1 -> 0)."""
    if step >= 1:
        return 0
    text = f"{step:.6f}".rstrip("0")
    return len(text.split(".")[1]) if "." in text else 0


def _fmt_value(value, step: float) -> str:
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    d = max(_decimals(step), 2)
    text = f"{float(value):.{d}f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def _snap(raw: float, spec) -> object:
    step = spec.step
    value = round(round(raw / step) * step, _decimals(step))
    if spec.kind == "int" or (step >= 1 and float(value).is_integer()):
        return int(round(value))
    return float(value)


class ScrollFrame(ttk.Frame):
    """A vertically scrollable frame (``.inner`` holds the content)."""

    def __init__(self, master):
        super().__init__(master)
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0)
        self.vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vsb.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.vsb.grid(row=0, column=1, sticky="ns")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.inner = ttk.Frame(self.canvas)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        self.bind_all("<MouseWheel>", self._on_wheel, add="+")

    def _on_wheel(self, event):
        # Only scroll when the pointer is over this panel (bind_all sees every wheel event).
        w = self.winfo_containing(event.x_root, event.y_root)
        while w is not None and w is not self:
            w = w.master
        if w is self and self.canvas.yview() != (0.0, 1.0):
            self.canvas.yview_scroll(int(-event.delta / 120), "units")

    def scroll_to_bottom(self):
        self.update_idletasks()
        self.canvas.yview_moveto(1.0)


class ParamRow:
    """Label + slider + value box (numbers) or label + dropdown (choices)."""

    def __init__(self, parent, row: int, block: FilterBlock, spec, notify: Callable[[], None]):
        self.block, self.spec, self.notify = block, spec, notify
        self._busy = False
        label = ttk.Label(parent, text=spec.title, style="Param.TLabel")
        label.grid(row=row, column=0, sticky="w", padx=(4, 8), pady=2)
        value = block.params.get(spec.name, spec.default)
        if spec.kind == "choice":
            self.var = tk.StringVar(value=str(value))
            box = ttk.Combobox(parent, textvariable=self.var, values=[str(c) for c in spec.choices],
                               state="readonly", width=12)
            box.grid(row=row, column=1, columnspan=2, sticky="w", pady=2)
            box.bind("<<ComboboxSelected>>", self._on_choice)
            self.tip = HoverTip([label, box], self._tip)
            box.bind("<ButtonPress>", lambda _e: self.tip.hide(), add="+")  # don't cover the dropdown list
            return
        lo, hi = min(spec.min, float(value)), max(spec.max, float(value))  # never clip an existing value
        self.scale_var = tk.DoubleVar(value=float(value))
        self.scale = ttk.Scale(parent, from_=lo, to=hi, variable=self.scale_var, command=self._on_slide)
        self.scale.grid(row=row, column=1, sticky="ew", pady=2)
        self.var = tk.StringVar(value=_fmt_value(value, spec.step))
        entry = ttk.Spinbox(parent, textvariable=self.var, width=8, from_=-1e9, to=1e9,
                            increment=spec.step, command=self._on_entry)
        entry.grid(row=row, column=2, sticky="e", padx=(6, 4), pady=2)
        entry.bind("<Return>", self._on_entry)
        entry.bind("<FocusOut>", self._on_entry)
        self.tip = HoverTip([label, self.scale, entry], self._tip)

    def _tip(self):
        value = self.block.params.get(self.spec.name, self.spec.default)
        text = str(value) if self.spec.kind == "choice" else _fmt_value(value, self.spec.step)
        return tip_lines(self.spec, value, text)

    def _on_choice(self, _event=None):
        raw = self.var.get()
        match = next((c for c in self.spec.choices if str(c) == raw), raw)
        self.block.set_param(self.spec.name, match)
        self.notify()
        self.tip.refresh()

    def _on_slide(self, _raw):
        if self._busy:
            return
        value = _snap(self.scale_var.get(), self.spec)
        if value == self.block.params.get(self.spec.name):
            return
        self._busy = True
        self.var.set(_fmt_value(value, self.spec.step))
        self._busy = False
        self.block.set_param(self.spec.name, value)
        self.notify()
        self.tip.refresh()

    def _on_entry(self, _event=None):
        if self._busy:
            return
        current = self.block.params.get(self.spec.name)
        if self.var.get().strip() == _fmt_value(current, self.spec.step):
            return  # display is rounded; don't overwrite an exact value the user didn't touch
        try:
            raw = float(self.var.get())
        except ValueError:
            self.var.set(_fmt_value(self.block.params.get(self.spec.name), self.spec.step))
            return
        value = int(round(raw)) if self.spec.kind == "int" else raw
        if isinstance(value, float) and value.is_integer() and self.spec.step >= 1:
            value = int(value)
        self._busy = True
        if raw < float(self.scale.cget("from")):
            self.scale.configure(from_=raw)
        if raw > float(self.scale.cget("to")):
            self.scale.configure(to=raw)
        self.scale_var.set(raw)
        self.var.set(_fmt_value(value, self.spec.step))
        self._busy = False
        if value != self.block.params.get(self.spec.name):
            self.block.set_param(self.spec.name, value)
            self.notify()
            self.tip.refresh()


class BlockWidget(ttk.Frame):
    def __init__(self, panel: "ControlsPanel", index: int, block, collapsed: bool):
        super().__init__(panel.scroll.inner, padding=(6, 4), style="Block.TFrame")
        self.panel, self.index, self.block = panel, index, block
        self.columnconfigure(0, weight=1)

        header = ttk.Frame(self, style="Block.TFrame")
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(3, weight=1)

        handle = ttk.Label(header, text="⠿", cursor="fleur", style="Handle.TLabel")
        handle.grid(row=0, column=0, padx=(0, 4))
        handle.bind("<ButtonPress-1>", lambda e: panel.drag_start(self, e))
        handle.bind("<B1-Motion>", panel.drag_motion)
        handle.bind("<ButtonRelease-1>", panel.drag_end)

        self.collapsed = collapsed
        self.arrow = ttk.Label(header, text="▸" if collapsed else "▾", cursor="hand2", width=2,
                               style="Param.TLabel")
        self.arrow.grid(row=0, column=1)
        self.arrow.bind("<Button-1>", lambda _e: self.toggle_collapse())

        self.enabled_var = tk.BooleanVar(value=block.enabled)
        ttk.Checkbutton(header, variable=self.enabled_var, command=self._on_enabled,
                        style="Block.TCheckbutton").grid(row=0, column=2)

        title = block.spec.label if isinstance(block, FilterBlock) else "Custom code"
        label_text = " / ".join(t.strip(" #") for t in block.label if t.strip(" #"))
        if len(label_text) > 32:  # long comments would squeeze the filter name out of the header
            label_text = label_text[:31].rstrip() + "…"
        self.title = ttk.Label(header, text=title, style="BlockTitle.TLabel", cursor="hand2")
        self.title.grid(row=0, column=3, sticky="w")
        self.title.bind("<Button-1>", lambda _e: self.toggle_collapse())
        if label_text:
            ttk.Label(header, text=label_text, style="Note.TLabel").grid(row=0, column=4, sticky="e", padx=(6, 6))

        ttk.Button(header, text="⧉", width=3, command=lambda: panel.duplicate(self.index)).grid(row=0, column=5)
        ttk.Button(header, text="✕", width=3, command=lambda: panel.remove(self.index)).grid(row=0, column=6, padx=(2, 0))

        self.body = ttk.Frame(self, style="Block.TFrame", padding=(22, 4, 0, 2))
        self.body.columnconfigure(0, minsize=128)  # same label width in every block -> sliders line up
        self.body.columnconfigure(1, weight=1)
        if isinstance(block, FilterBlock):
            self.rows = [ParamRow(self.body, r, block, spec, lambda: panel.changed("param"))
                         for r, spec in enumerate(block.spec.params)]
        else:
            lines = block.code.splitlines() or [""]
            text = tk.Text(self.body, height=min(8, len(lines)), wrap="none", font=("Consolas", 9),
                           background="#f4f4f2", relief="flat", borderwidth=4)
            text.insert("1.0", block.code)
            text.configure(state="disabled")
            text.grid(row=0, column=0, columnspan=3, sticky="ew")
            ttk.Label(self.body, text="Not a recognised filter: kept as-is. Edit it in the Script tab.",
                      style="Note.TLabel").grid(row=1, column=0, columnspan=3, sticky="w", pady=(2, 0))
        if not collapsed:
            self.body.grid(row=1, column=0, sticky="ew")
        self._style_enabled()

    def toggle_collapse(self):
        self.collapsed = not self.collapsed
        self.arrow.configure(text="▸" if self.collapsed else "▾")
        if self.collapsed:
            self.body.grid_remove()
        else:
            self.body.grid(row=1, column=0, sticky="ew")
        self.panel.collapsed[self.block.uid] = self.collapsed

    def _on_enabled(self):
        self.block.enabled = bool(self.enabled_var.get())
        self._style_enabled()
        self.panel.changed("toggle")

    def _style_enabled(self):
        self.title.configure(style="BlockTitle.TLabel" if self.block.enabled else "BlockTitleOff.TLabel")


class ControlsPanel(ttk.Frame):
    def __init__(self, master, on_change: Callable[[str], None]):
        super().__init__(master)
        self.on_change = on_change
        self.chain: Optional[Chain] = None
        self.collapsed: Dict[int, bool] = {}
        self.widgets: List[BlockWidget] = []
        self.locked = False
        self._drag = None

        style = ttk.Style(self)
        style.configure("Block.TFrame", background="#ffffff")
        style.configure("BlockTitle.TLabel", font=("TkDefaultFont", 10, "bold"), background="#ffffff")
        style.configure("BlockTitleOff.TLabel", font=("TkDefaultFont", 10, "bold overstrike"),
                        foreground=MUTED, background="#ffffff")
        style.configure("Note.TLabel", foreground=MUTED, background="#ffffff")
        style.configure("Param.TLabel", background="#ffffff")
        style.configure("Block.TCheckbutton", background="#ffffff")
        style.configure("Handle.TLabel", foreground=MUTED, background="#ffffff", font=("TkDefaultFont", 12))
        style.configure("Banner.TLabel", foreground="#7a4b00", background="#fff3cd", padding=(8, 5))
        style.configure("Error.TLabel", foreground="#8a1c1c", background="#fde2e1", padding=(8, 5))

        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.banner = ttk.Label(self, text="", wraplength=520, justify="left")
        self.scroll = ScrollFrame(self)
        self.scroll.grid(row=1, column=0, sticky="nsew")
        self.scroll.inner.columnconfigure(0, weight=1)
        self.drop_line = tk.Frame(self.scroll.inner, height=3, background=ACCENT)

    # ------------------------------------------------------------- build
    def set_chain(self, chain: Chain, *, keep_layout_from: Optional[Chain] = None):
        """Show ``chain``. When it is a re-parse of the previous chain with the same
        block count, collapse states are carried over by position."""
        old_vis = self.chain.visible if self.chain is not None else []
        if keep_layout_from is not None and len(old_vis) == len(chain.visible):
            self.collapsed = {new.uid: self.collapsed.get(old.uid, False) for old, new in zip(old_vis, chain.visible)}
        self.chain = chain
        self.locked = False
        self.rebuild()
        if keep_layout_from is None:
            self.scroll.canvas.yview_moveto(0.0)

    def rebuild(self):
        for w in self.widgets:
            w.destroy()
        self.widgets = []
        for child in self.scroll.inner.winfo_children():
            if child is not self.drop_line:
                child.destroy()
        # The old rows' tk variables sit in reference cycles. Free them here on the Tk thread:
        # if a render thread's allocations triggered the collection instead, Tk would complain
        # "main thread is not in main loop" (and leak the Tcl variables).
        gc.collect()
        chain = self.chain
        if chain is None:
            return
        self._update_banner()
        vis = chain.visible
        if not vis:
            ttk.Label(self.scroll.inner, text="No filters yet. Use “Add Filter” to start a chain.",
                      style="Note.TLabel", padding=12).grid(row=0, column=0, sticky="w")
        for i, block in enumerate(vis):
            w = BlockWidget(self, i, block, self.collapsed.get(block.uid, False))
            w.grid(row=i, column=0, sticky="ew", padx=2, pady=(0, 4))
            self.widgets.append(w)

    def _update_banner(self, error: str = ""):
        if error:
            self.banner.configure(text=error, style="Error.TLabel")
        elif self.chain is not None and not self.chain.is_linear:
            self.banner.configure(style="Banner.TLabel", text=(
                "This script contains custom code, so each block keeps its own variable names. "
                "Reordering blocks can break the data flow; check the Script tab."))
        else:
            self.banner.grid_remove()
            return
        self.banner.grid(row=0, column=0, sticky="ew", pady=(0, 4))

    def show_error(self, message: str):
        """Script doesn't parse: freeze controls until it is fixed."""
        self.locked = True
        self._update_banner(message)

    def scroll_to_end(self):
        self.scroll.scroll_to_bottom()

    # ------------------------------------------------------------- edits
    def changed(self, kind: str):
        if not self.locked:
            self.on_change(kind)

    def remove(self, index: int):
        if self.locked:
            return
        self.chain.remove(index)
        self.rebuild()
        self.changed("structure")

    def duplicate(self, index: int):
        if self.locked:
            return
        self.chain.duplicate(index)
        self.rebuild()
        self.changed("structure")

    # ------------------------------------------------------------- drag to reorder
    def _drop_index(self, y_root: int) -> int:
        for i, w in enumerate(self.widgets):
            mid = w.winfo_rooty() + w.winfo_height() / 2
            if y_root < mid:
                return i
        return len(self.widgets)

    def drag_start(self, widget: BlockWidget, _event):
        if self.locked:
            return
        self._drag = widget.index

    def drag_motion(self, event):
        if self._drag is None or not self.widgets:
            return
        k = self._drop_index(event.y_root)
        if k < len(self.widgets):
            y = self.widgets[k].winfo_y() - 3
        else:
            last = self.widgets[-1]
            y = last.winfo_y() + last.winfo_height()
        self.drop_line.place(x=0, y=max(0, y), relwidth=1.0)
        self.drop_line.lift()
        # auto-scroll near the edges
        top, bottom = self.scroll.canvas.winfo_rooty(), self.scroll.canvas.winfo_rooty() + self.scroll.canvas.winfo_height()
        if event.y_root < top + 20:
            self.scroll.canvas.yview_scroll(-1, "units")
        elif event.y_root > bottom - 20:
            self.scroll.canvas.yview_scroll(1, "units")

    def drag_end(self, event):
        if self._drag is None:
            return
        src = self._drag
        self._drag = None
        self.drop_line.place_forget()
        k = self._drop_index(event.y_root)
        dst = k - 1 if k > src else k
        if dst != src:
            self.chain.move(src, dst)
            self.rebuild()
            self.changed("structure")
