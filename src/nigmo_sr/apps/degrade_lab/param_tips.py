"""Hover popups for parameter rows: what the parameter does and what each end of the slider means.

``tip_lines`` builds the text (no Tk, so it is testable); ``HoverTip`` shows it
under the hovered row and follows the value while you drag the slider.
"""
import tkinter as tk
from typing import Callable, List, Sequence, Tuple

#: (text, role); role is "title" | "text" | "active" | "inactive"
TipLine = Tuple[str, str]

BG = "#ffffff"
BORDER = "#c9ccd1"
INK = "#1f2328"
MUTED = "#8a8f98"
ACCENT = "#2f6feb"
WRAP = 340


def tip_lines(spec, value, value_text: str) -> List[TipLine]:
    """Popup text for ``spec`` (a ``ParamSpec``) at ``value``; empty when it has no help."""
    h = spec.help
    if h is None:
        return []
    lines: List[TipLine] = [(f"{spec.title} = {value_text}", "title"), (h.text, "text")]
    if spec.kind == "choice":
        for choice in spec.choices:
            note = h.mark(choice)
            if note:
                active = str(choice) == str(value)
                lines.append((f"{'▸' if active else '·'} {choice}: {note}", "active" if active else "inactive"))
        return lines
    note = h.mark(value)
    if note:
        lines.append((f"▸ {note}", "active"))
    if h.low or h.high:
        pivot = (float(spec.min) + float(spec.max)) / 2 if h.pivot is None else float(h.pivot)
        v = float(value)
        # On a special value (e.g. 0 = off) neither end applies; at an explicit pivot neither does either.
        side = None if note or (h.pivot is not None and v == pivot) else ("low" if v < pivot else "high")
        for end, text in (("low", h.low), ("high", h.high)):
            if text:
                head = "◀ Lower values" if end == "low" else "▶ Higher values"
                lines.append((f"{head}: {text}", "active" if side == end else "inactive"))
    return lines


class HoverTip:
    """Popup under a row of widgets, shown after a short hover; ``refresh()`` after the value changes."""

    DELAY_MS = 450
    HIDE_GRACE_MS = 120   # moving between the row's widgets must not make it flicker

    def __init__(self, widgets: Sequence[tk.Widget], content: Callable[[], List[TipLine]]):
        self.widgets = list(widgets)
        self.content = content
        self.win = None
        self._shown_lines = None
        self._after_show = self._after_hide = None
        for w in self.widgets:
            w.bind("<Enter>", self._enter, add="+")
            w.bind("<Leave>", self._leave, add="+")
            w.bind("<MouseWheel>", lambda _e: self.hide(), add="+")
            w.bind("<Destroy>", lambda _e: self.hide(), add="+")
        anchor = self.widgets[0]
        self._root = anchor.winfo_toplevel()

    # ---- hover --------------------------------------------------------------------
    def _enter(self, _event=None):
        self._cancel("_after_hide")
        if self.win is None and self._after_show is None:
            self._after_show = self.widgets[0].after(self.DELAY_MS, self.show)

    def _leave(self, _event=None):
        self._cancel("_after_show")
        if self.win is not None and self._after_hide is None:
            self._after_hide = self.widgets[0].after(self.HIDE_GRACE_MS, self.hide)

    def _cancel(self, name):
        job = getattr(self, name)
        if job is not None:
            try:
                self.widgets[0].after_cancel(job)
            except tk.TclError:
                pass
            setattr(self, name, None)

    # ---- popup --------------------------------------------------------------------
    def show(self):
        self._after_show = None
        lines = self.content()
        if not lines:
            return
        try:
            if self.win is None:
                self.win = tk.Toplevel(self._root, background=BORDER)
                self.win.overrideredirect(True)
                self.win.attributes("-topmost", True)
            self._render(lines)
            self._place()
        except tk.TclError:  # the row was destroyed under us
            self.win = None

    def refresh(self):
        if self.win is not None:
            self.show()

    def hide(self):
        self._cancel("_after_show")
        self._cancel("_after_hide")
        if self.win is not None:
            try:
                self.win.destroy()
            except tk.TclError:
                pass
            self.win = None
            self._shown_lines = None

    def _render(self, lines: List[TipLine]):
        if lines == self._shown_lines:
            return
        for child in self.win.winfo_children():
            child.destroy()
        body = tk.Frame(self.win, background=BG, padx=9, pady=6)
        body.pack(padx=1, pady=1)
        for text, role in lines:
            font = ("Segoe UI", 9, "bold") if role in ("title", "active") else ("Segoe UI", 9)
            fg = {"title": INK, "text": INK, "active": ACCENT, "inactive": MUTED}[role]
            pad = (0, 4) if role == "text" else (1, 1)
            tk.Label(body, text=text, font=font, fg=fg, bg=BG, justify="left", anchor="w",
                     wraplength=WRAP).pack(anchor="w", fill="x", pady=pad)
        self._shown_lines = lines

    def _place(self):
        """Just below the row (above it near the bottom of the screen), left-aligned with its label."""
        self.win.update_idletasks()
        live = [w for w in self.widgets if w.winfo_ismapped()]
        if not live:
            self.hide()
            return
        x = live[0].winfo_rootx()
        top = min(w.winfo_rooty() for w in live)
        bottom = max(w.winfo_rooty() + w.winfo_height() for w in live)
        tw, th = self.win.winfo_reqwidth(), self.win.winfo_reqheight()
        sw, sh = self.win.winfo_screenwidth(), self.win.winfo_screenheight()
        y = bottom + 4 if bottom + 4 + th <= sh else top - th - 4
        x = max(0, min(x, sw - tw))
        self.win.geometry(f"+{x}+{max(0, y)}")
