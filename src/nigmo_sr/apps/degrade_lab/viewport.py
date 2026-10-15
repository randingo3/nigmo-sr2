"""Zoomable, pannable image canvas used for the source/output panes."""
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk


class ImageViewport(ttk.Frame):
    def __init__(self, master, title="Preview"):
        super().__init__(master)
        self.title = ttk.Label(self, text=title, font=("TkDefaultFont", 10, "bold"))
        self.title.pack(anchor="w", padx=6, pady=(6, 0))

        self.toolbar = ttk.Frame(self)
        self.toolbar.pack(fill="x", padx=6, pady=4)

        self.fit_btn = ttk.Button(self.toolbar, text="Fit to Pane")
        self.fit_btn.pack(side="left", padx=(0, 4))
        self.one_to_one_btn = ttk.Button(self.toolbar, text="1:1 Scale")
        self.one_to_one_btn.pack(side="left", padx=(0, 4))
        self.zoom_out_btn = ttk.Button(self.toolbar, text="-")
        self.zoom_out_btn.pack(side="left")
        self.zoom_in_btn = ttk.Button(self.toolbar, text="+")
        self.zoom_in_btn.pack(side="left", padx=(4, 0))

        self.zoom_menu = tk.Menu(self, tearoff=False)
        self.zoom_menu.add_command(
            label="Zoom to 200%",
            command=lambda: self.set_zoom_scale(2.0, recenter=True),
        )
        self.zoom_menu.add_command(
            label="Zoom to 400%",
            command=lambda: self.set_zoom_scale(4.0, recenter=True),
        )

        self.info_var = tk.StringVar(value="No image")
        ttk.Label(self.toolbar, textvariable=self.info_var).pack(side="right")

        self.canvas = tk.Canvas(self, background="#222222", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        self.original_image = None
        self.tk_image = None
        self.image_item = None
        self.scale = 1.0
        self.offset_x = 0.0
        self.offset_y = 0.0
        self._dragging = False
        self._last_drag = (0, 0)

        self.fit_btn.configure(command=self.fit_to_pane)
        self.one_to_one_btn.configure(command=self.set_actual_size)
        self.zoom_in_btn.configure(command=lambda: self.zoom_at(1.15))
        self.zoom_out_btn.configure(command=lambda: self.zoom_at(1 / 1.15))
        self.zoom_in_btn.bind("<Button-3>", self._show_zoom_menu)
        self.zoom_in_btn.bind("<Button-2>", self._show_zoom_menu)
        self.zoom_in_btn.bind("<Control-Button-1>", self._show_zoom_menu)

        self.canvas.bind("<Configure>", self._on_resize)
        self.canvas.bind("<ButtonPress-1>", self._on_drag_start)
        self.canvas.bind("<B1-Motion>", self._on_drag_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_drag_end)
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)
        self.canvas.bind("<Button-4>", lambda e: self._on_mousewheel_linux(e, 1))
        self.canvas.bind("<Button-5>", lambda e: self._on_mousewheel_linux(e, -1))
        self.canvas.bind("<Double-Button-1>", lambda e: self.fit_to_pane())

    def get_view_state(self):
        return {
            "scale": self.scale,
            "offset_x": self.offset_x,
            "offset_y": self.offset_y,
        }

    def set_image(self, image, preserve_view=False):
        prev = self.get_view_state()
        self.original_image = image.copy() if image is not None else None
        if self.original_image is None:
            self.tk_image = None
            self.canvas.delete("all")
            self.info_var.set("No image")
            return
        self.info_var.set(f"{self.original_image.width}×{self.original_image.height}  |  {self.scale * 100:.0f}%")
        if preserve_view:
            self.scale = max(0.02, min(32.0, float(prev.get("scale", 1.0))))
            self.offset_x = float(prev.get("offset_x", 0.0))
            self.offset_y = float(prev.get("offset_y", 0.0))
            self._render()
        else:
            self.fit_to_pane()

    def _on_resize(self, _event=None):
        if self.original_image is not None and (self.image_item is None or self.scale == 1.0):
            self._render()

    def fit_to_pane(self):
        if self.original_image is None:
            return
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        iw, ih = self.original_image.size
        self.scale = min(cw / iw, ch / ih)
        self.offset_x = 0.0
        self.offset_y = 0.0
        self._render()

    def set_actual_size(self):
        if self.original_image is None:
            return
        self.scale = 1.0
        self.offset_x = 0.0
        self.offset_y = 0.0
        self._render()

    def set_zoom_scale(self, scale, center=None, recenter=False):
        if self.original_image is None:
            return

        old_scale = max(0.02, float(self.scale))
        new_scale = max(0.02, min(32.0, float(scale)))

        # The fixed 200%/400% menu commands are intended to show the image
        # centered in the pane, regardless of any previous pan position.
        if recenter:
            self.scale = new_scale
            self.offset_x = 0.0
            self.offset_y = 0.0
            self._render()
            return

        factor = new_scale / old_scale
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        canvas_cx = cw / 2.0
        canvas_cy = ch / 2.0

        if center is None:
            pivot_x, pivot_y = canvas_cx, canvas_cy
        else:
            pivot_x, pivot_y = center

        # offset_x/y describe the image center relative to the canvas center.
        # Convert that to absolute canvas coordinates, scale it around the
        # requested pivot, then convert it back to a relative offset.
        image_center_x = canvas_cx + self.offset_x
        image_center_y = canvas_cy + self.offset_y
        new_center_x = pivot_x + (image_center_x - pivot_x) * factor
        new_center_y = pivot_y + (image_center_y - pivot_y) * factor

        self.scale = new_scale
        self.offset_x = new_center_x - canvas_cx
        self.offset_y = new_center_y - canvas_cy
        self._render()

    def zoom_at(self, factor, center=None):
        self.set_zoom_scale(self.scale * factor, center=center)

    def _show_zoom_menu(self, event):
        try:
            self.zoom_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.zoom_menu.grab_release()
        return "break"

    def _on_mousewheel(self, event):
        factor = 1.1 if event.delta > 0 else 1 / 1.1
        self.zoom_at(factor, center=(event.x, event.y))

    def _on_mousewheel_linux(self, event, direction):
        factor = 1.1 if direction > 0 else 1 / 1.1
        self.zoom_at(factor, center=(event.x, event.y))

    def _on_drag_start(self, event):
        self._dragging = True
        self._last_drag = (event.x, event.y)

    def _on_drag_move(self, event):
        if not self._dragging:
            return
        dx = event.x - self._last_drag[0]
        dy = event.y - self._last_drag[1]
        self._last_drag = (event.x, event.y)
        self.offset_x += dx
        self.offset_y += dy
        self._render()

    def _on_drag_end(self, _event):
        self._dragging = False

    def _render(self):
        self.canvas.delete("all")
        if self.original_image is None:
            return

        iw, ih = self.original_image.size
        scaled_w = max(1, int(iw * self.scale))
        scaled_h = max(1, int(ih * self.scale))
        resized = self.original_image.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)
        self.tk_image = ImageTk.PhotoImage(resized)

        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        x = cw / 2 + self.offset_x
        y = ch / 2 + self.offset_y
        self.image_item = self.canvas.create_image(x, y, image=self.tk_image)

        self.info_var.set(f"{iw}×{ih}  |  {self.scale * 100:.0f}%")
