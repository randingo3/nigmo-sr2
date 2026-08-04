import ast
import io
import json
import keyword
import os
import random
import sys
import traceback
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

try:
    import numpy as np
except Exception:
    np = None

from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageOps, ImageStat, ImageTk

APP_NAME = "Image Script Lab"
APP_DIR = Path(__file__).resolve().parent
CONFIG_DIR = Path.home() / ".image_script_lab"
LEGACY_PRESETS_FILE = CONFIG_DIR / "presets.json"
ALL_PRESETS_FILE = APP_DIR / "all_presets.py"
DEFAULT_DEGRADE_PRESETS_FILE = APP_DIR / "degrade_presets.py"
SUPPORTED_IMAGE_TYPES = [
    ("Images", "*.png *.jpg *.jpeg *.bmp *.gif *.tif *.tiff *.webp"),
    ("All files", "*.*"),
]

DEFAULT_SCRIPT = """# `src_img` is the opened Pillow image.
# Create `out_img` as your result.
# Useful names already available:
#   Image, ImageFilter, ImageOps, ImageEnhance, ImageChops, ImageStat, np
#   apply_echo_effect, apply_lighten_bloom, degrade_chroma, apply_chroma_overshoot,
#   vertical_smear, horizontal_smear, directional_emboss, directional_halo,
#   apply_chromatic_aberration, jpeg_roundtrip, resize_for_degrade

out_img = src_img.filter(ImageFilter.DETAIL)
"""

BUILTIN_PRESETS = {
    "Blur": "out_img = src_img.filter(ImageFilter.GaussianBlur(radius=3))\n",
    "Sharpen": "out_img = src_img.filter(ImageFilter.UnsharpMask(radius=2, percent=180, threshold=3))\n",
    "Grayscale": "out_img = ImageOps.grayscale(src_img)\n",
    "Posterize": "out_img = ImageOps.posterize(src_img.convert('RGB'), bits=4)\n",
    "Edge Detect": "out_img = src_img.convert('RGB').filter(ImageFilter.FIND_EDGES)\n",
    "Auto Contrast": "out_img = ImageOps.autocontrast(src_img.convert('RGB'), cutoff=1)\n",
    "Emboss": "out_img = src_img.filter(ImageFilter.EMBOSS)\n",
    "Invert": "base = src_img.convert('RGB')\nout_img = ImageOps.invert(base)\n",
    "Warm Boost": "base = src_img.convert('RGB')\nbase = ImageEnhance.Color(base).enhance(1.2)\nr, g, b = base.split()\nr = r.point(lambda p: min(255, int(p * 1.08)))\nout_img = Image.merge('RGB', (r, g, b))\n",
    "Thumbnail Glow": "base = src_img.convert('RGB')\nblur = base.filter(ImageFilter.GaussianBlur(radius=8))\nout_img = Image.blend(base, blur, 0.35)\n",
    "Echo Ghosting": "out_img = apply_echo_effect(src_img, echo_radius=5, echo_opacity=1.2, darken_opacity=0.35)\n",
    "Lighten Bloom": "out_img = apply_lighten_bloom(src_img, blur_radius=1.9, strength=1.1)\n",
    "Chroma Blur + Shift": "out_img = degrade_chroma(src_img, blur_radius=1.5, axis='h', shift=2)\n",
    "Chroma Overshoot": "out_img = apply_chroma_overshoot(src_img, edge_threshold=24, edge_radius=2.0, saturation_boost=1.8)\n",
    "Horizontal Smear": "out_img = horizontal_smear(src_img, radius=2)\n",
    "Directional Halo Left": "out_img = directional_halo(src_img, direction='left', blur_radius=1.8, shift=2.0, strength=0.5, clip_value=24.0)\n",
    "Directional Halo Right": "out_img = directional_halo(src_img, direction='right', blur_radius=1.8, shift=2.0, strength=0.5, clip_value=24.0)\n",
    "Chromatic Aberration": "out_img = apply_chromatic_aberration(src_img, channel='b', axis='x', strength=2.0)\n",
    "Vertical Smear": "out_img = vertical_smear(src_img, radius=2)\n",
    "Directional Emboss Left": "out_img = directional_emboss(src_img, direction='left', strength=0.6)\n",
    "Directional Emboss Right": "out_img = directional_emboss(src_img, direction='right', strength=0.6)\n",
    "Resize for Degrade (2x)": "out_img = resize_for_degrade(src_img, scale_factor=2, resample='lanczos')\n",
    "JPEG Roundtrip": "out_img = jpeg_roundtrip(src_img, quality=65)\n",
    "Degrade Stack": "img = apply_echo_effect(src_img, echo_radius=5, echo_opacity=1.15, darken_opacity=0.25)\nimg = apply_lighten_bloom(img, blur_radius=1.8, strength=1.0)\nimg = directional_emboss(img, direction='right', strength=0.5)\nimg = degrade_chroma(img, blur_radius=1.25, axis='h', shift=2)\nout_img = jpeg_roundtrip(img, quality=72)\n",
}


from degradation_modules.degrade_filters import (
    RESAMPLE_MAP,
    apply_chroma_overshoot,
    apply_chromatic_aberration,
    apply_echo_effect,
    apply_lighten_bloom,
    degrade_chroma,
    directional_emboss,
    directional_halo,
    horizontal_smear,
    jpeg_roundtrip,
    resize_for_degrade,
    vertical_smear,
)


def _read_literal_mapping(path, variable_name):
    """Read a top-level literal dictionary without executing the Python file."""
    path = Path(path)
    if not path.exists():
        return {}
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(isinstance(target, ast.Name) and target.id == variable_name for target in targets):
            value = ast.literal_eval(node.value)
            if not isinstance(value, dict):
                raise ValueError(f"{variable_name} in {path.name} must be a dictionary.")
            return {str(k): str(v) for k, v in value.items()}
    return {}


def _write_all_presets(path, presets):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        '"""Custom presets saved by Image Script Lab.\n\n',
        "The values are executable Image Script Lab filter scripts. This file is read\n",
        "when the app opens and is safe to edit while the app is closed.\n",
        '"""\n\n',
        "APP_PRESETS = {\n",
    ]
    for name in sorted(presets, key=str.casefold):
        lines.append(f"    {name!r}: {presets[name]!r},\n")
    lines.append("}\n")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(lines), encoding="utf-8")
    tmp.replace(path)


def _static_value(node):
    """Evaluate numeric/string literals and simple constant arithmetic."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in {"True", "False", "None"}:
        return {"True": True, "False": False, "None": None}[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _static_value(node.operand)
        if not isinstance(value, (int, float)):
            raise ValueError("Unary operator requires a number.")
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Pow)):
        left = _static_value(node.left)
        right = _static_value(node.right)
        if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
            raise ValueError("Constant arithmetic requires numbers.")
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        return left ** right
    if isinstance(node, ast.List):
        return [_static_value(item) for item in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_static_value(item) for item in node.elts)
    if isinstance(node, ast.Attribute):
        # Image.Resampling.LANCZOS and similar enums become their preset spelling.
        return node.attr.lower()
    raise ValueError("Parameter must be a literal value or simple constant arithmetic.")


def _call_basename(call):
    if not isinstance(call, ast.Call):
        return None
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _arguments_for_call(call, parameter_names, defaults, skip_first_positional=True):
    values = dict(defaults)
    positional = list(call.args[1:] if skip_first_positional else call.args)
    if len(positional) > len(parameter_names):
        raise ValueError("Too many positional parameters.")
    for name, node in zip(parameter_names, positional):
        values[name] = _static_value(node)
    for kw in call.keywords:
        if kw.arg is None:
            raise ValueError("**kwargs cannot be exported.")
        if kw.arg not in parameter_names:
            raise ValueError(f"Unsupported parameter: {kw.arg}")
        values[kw.arg] = _static_value(kw.value)
    return values


def _fixed_range(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return (value, value)
    return value


def _make_step(op, values, categorical=(), scalar=()):
    step = {"op": op}
    for key, value in values.items():
        if key in scalar:
            step[key] = value
        elif key in categorical:
            if isinstance(value, (list, tuple)):
                step[key] = list(value)
            else:
                step[key] = [value]
        else:
            step[key] = _fixed_range(value)
    step["probability"] = 1.0
    return step


_HELPER_EXPORT_SPECS = {
    "apply_echo_effect": {
        "op": "echo",
        "params": ("echo_radius", "echo_opacity", "darken_opacity"),
        "defaults": {"echo_radius": 5, "echo_opacity": 1.2, "darken_opacity": 0.35},
    },
    "apply_lighten_bloom": {
        "op": "lighten_bloom",
        "params": ("blur_radius", "strength"),
        "defaults": {"blur_radius": 1.9, "strength": 1.1},
    },
    "degrade_chroma": {
        "op": "chroma",
        "params": ("blur_radius", "axis", "shift"),
        "defaults": {"blur_radius": 1.5, "axis": "h", "shift": 2},
        "categorical": ("axis",),
    },
    "apply_chroma_overshoot": {
        "op": "chroma_overshoot",
        "params": ("edge_threshold", "edge_radius", "saturation_boost"),
        "defaults": {"edge_threshold": 24, "edge_radius": 2.0, "saturation_boost": 1.8},
    },
    "vertical_smear": {
        "op": "vertical_smear",
        "params": ("radius",),
        "defaults": {"radius": 2},
    },
    "horizontal_smear": {
        "op": "horizontal_smear",
        "params": ("radius",),
        "defaults": {"radius": 2},
    },
    "directional_emboss": {
        "op": "emboss",
        "params": ("direction", "strength"),
        "defaults": {"direction": "right", "strength": 0.6},
        "categorical": ("direction",),
    },
    "directional_halo": {
        "op": "directional_halo",
        "params": ("direction", "blur_radius", "shift", "strength", "clip_value", "darken", "brighten"),
        "defaults": {"direction": "left", "blur_radius": 1.8, "shift": 2.0, "strength": 0.5, "clip_value": 24.0, "darken": 1.0, "brighten": 1.0},
        "categorical": ("direction",),
    },
    "apply_chromatic_aberration": {
        "op": "chromatic_aberration",
        "params": ("channel", "axis", "strength", "compensation_ratio"),
        "defaults": {"channel": "r", "axis": "x", "strength": 1.0, "compensation_ratio": 1.0 / 3.0},
        "categorical": ("channel", "axis"),
    },
    "jpeg_roundtrip": {
        "op": "jpeg",
        "params": ("quality",),
        "defaults": {"quality": 65},
    },
    "resize_for_degrade": {
        "op": "resize",
        "params": ("scale_factor", "resample"),
        "defaults": {"scale_factor": 2, "resample": "lanczos"},
        "categorical": ("resample",),
        "scalar": ("scale_factor",),
    },
}


def _target_names(stmt):
    if isinstance(stmt, ast.Assign):
        targets = stmt.targets
    elif isinstance(stmt, ast.AnnAssign):
        targets = [stmt.target]
    else:
        return set()
    names = set()
    for target in targets:
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            names.update(item.id for item in target.elts if isinstance(item, ast.Name))
    return names


def _looks_like_image_call(call):
    if not isinstance(call, ast.Call):
        return False
    if call.args and isinstance(call.args[0], ast.Name) and call.args[0].id in {"img", "src_img", "out_img", "base"}:
        return True
    if isinstance(call.func, ast.Attribute) and call.func.attr in {"filter", "resize"}:
        return True
    return False


def _infer_resize_factor(size_node):
    if not isinstance(size_node, (ast.Tuple, ast.List)) or len(size_node.elts) != 2:
        return None
    factors = []
    dimensions = []
    for item in size_node.elts:
        if not isinstance(item, ast.BinOp) or not isinstance(item.op, (ast.Div, ast.FloorDiv)):
            return None
        if not isinstance(item.left, ast.Attribute) or item.left.attr not in {"width", "height"}:
            return None
        try:
            factor = _static_value(item.right)
        except Exception:
            return None
        dimensions.append(item.left.attr)
        factors.append(factor)
    if set(dimensions) != {"width", "height"} or factors[0] != factors[1]:
        return None
    if not isinstance(factors[0], (int, float)) or factors[0] <= 0:
        return None
    return factors[0]


def _extract_step_from_call(call):
    name = _call_basename(call)
    if name in _HELPER_EXPORT_SPECS:
        spec = _HELPER_EXPORT_SPECS[name]
        values = _arguments_for_call(call, spec["params"], spec["defaults"], skip_first_positional=True)
        return _make_step(
            spec["op"],
            values,
            categorical=spec.get("categorical", ()),
            scalar=spec.get("scalar", ()),
        )

    if isinstance(call.func, ast.Attribute) and call.func.attr == "filter":
        if len(call.args) != 1 or not isinstance(call.args[0], ast.Call):
            raise ValueError("Only ImageFilter.GaussianBlur(...) and UnsharpMask(...) can be exported.")
        filter_call = call.args[0]
        filter_name = _call_basename(filter_call)
        if filter_name == "GaussianBlur":
            values = _arguments_for_call(filter_call, ("radius",), {"radius": 2}, skip_first_positional=False)
            return _make_step("gaussian_blur", values)
        if filter_name == "UnsharpMask":
            values = _arguments_for_call(
                filter_call,
                ("radius", "percent", "threshold"),
                {"radius": 2, "percent": 150, "threshold": 3},
                skip_first_positional=False,
            )
            return _make_step("unsharp_mask", values)
        raise ValueError(f"ImageFilter.{filter_name or '?'} is not supported by the degradation preset engine.")

    if isinstance(call.func, ast.Attribute) and call.func.attr == "resize":
        if not call.args:
            raise ValueError("resize() is missing its target size.")
        factor = _infer_resize_factor(call.args[0])
        if factor is None:
            raise ValueError(
                "Cannot infer a scale factor from resize(). Use "
                "resize_for_degrade(img, scale_factor=2, resample='lanczos') instead."
            )
        resample = "lanczos"
        if len(call.args) >= 2:
            resample = _static_value(call.args[1])
        for kw in call.keywords:
            if kw.arg == "resample":
                resample = _static_value(kw.value)
        return _make_step(
            "resize",
            {"scale_factor": factor, "resample": resample},
            categorical=("resample",),
            scalar=("scale_factor",),
        )

    return None


def _nested_input_call(call):
    if not isinstance(call, ast.Call):
        return None
    if isinstance(call.func, ast.Attribute) and call.func.attr in {"filter", "resize"}:
        return call.func.value if isinstance(call.func.value, ast.Call) else None
    if call.args and isinstance(call.args[0], ast.Call):
        return call.args[0]
    return None


def _extract_call_chain(call, steps, warnings):
    nested = _nested_input_call(call)
    if nested is not None:
        _extract_call_chain(nested, steps, warnings)
    try:
        step = _extract_step_from_call(call)
    except Exception as exc:
        warnings.append(f"Line {getattr(call, 'lineno', '?')}: {exc}")
        return
    if step is not None:
        steps.append(step)


def script_to_degrade_steps(script):
    """Convert a linear Image Script Lab stack to degradation-preset steps."""
    tree = ast.parse(script, filename="<image-script>")
    body = tree.body
    process_functions = [node for node in body if isinstance(node, ast.FunctionDef) and node.name == "process"]
    if process_functions:
        body = process_functions[-1].body

    steps = []
    warnings = []
    for stmt in body:
        value = None
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            value = stmt.value
        elif isinstance(stmt, ast.Return):
            value = stmt.value
        if not isinstance(value, ast.Call):
            continue

        before = len(steps)
        _extract_call_chain(value, steps, warnings)
        if len(steps) == before and _looks_like_image_call(value):
            name = _call_basename(value) or "unknown call"
            warnings.append(f"Line {getattr(value, 'lineno', '?')}: {name} was not exported.")

    return steps, warnings


def _format_step(step, indent="            "):
    parts = []
    for key, value in step.items():
        parts.append(f"{key!r}: {value!r}")
    return indent + "{" + ", ".join(parts) + "},"


def format_degrade_preset_entry(name, description, steps, key_indent="    "):
    lines = [f"{key_indent}{name!r}: {{"]
    lines.append(f"{key_indent}    'description': {description!r},")
    lines.append(f"{key_indent}    'steps': [")
    for step in steps:
        lines.append(_format_step(step, indent=key_indent + "        "))
    lines.append(f"{key_indent}    ],")
    lines.append(f"{key_indent}}},")
    return "\n".join(lines) + "\n"


def _line_start_offsets(source):
    offsets = [0]
    for index, char in enumerate(source):
        if char == "\n":
            offsets.append(index + 1)
    return offsets


def _absolute_offset(offsets, lineno, col_offset):
    return offsets[lineno - 1] + col_offset


def upsert_degrade_preset(path, name, description, steps):
    """Insert or replace one PRESETS entry while preserving the rest of the file."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("PRESETS = {\n}\n", encoding="utf-8")

    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    presets_dict = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "PRESETS" for target in node.targets):
            if not isinstance(node.value, ast.Dict):
                raise ValueError("PRESETS must be a dictionary literal.")
            presets_dict = node.value
            break
    if presets_dict is None:
        raise ValueError("Could not find a top-level PRESETS dictionary.")

    if not name:
        raise ValueError("Preset name cannot be empty.")
    if "\n" in name or "\r" in name:
        raise ValueError("Preset name cannot contain a newline.")

    offsets = _line_start_offsets(source)
    replacement = format_degrade_preset_entry(name, description, steps)
    existing_index = None
    for index, key_node in enumerate(presets_dict.keys):
        if isinstance(key_node, ast.Constant) and key_node.value == name:
            existing_index = index
            break

    if existing_index is not None:
        key_node = presets_dict.keys[existing_index]
        value_node = presets_dict.values[existing_index]
        start = offsets[key_node.lineno - 1]
        end = _absolute_offset(offsets, value_node.end_lineno, value_node.end_col_offset)
        while end < len(source) and source[end] in " \t":
            end += 1
        if end < len(source) and source[end] == ",":
            end += 1
        if end < len(source) and source[end] == "\r":
            end += 1
        if end < len(source) and source[end] == "\n":
            end += 1
        new_source = source[:start] + replacement + source[end:]
        action = "replaced"
    else:
        dict_start = _absolute_offset(offsets, presets_dict.lineno, presets_dict.col_offset)
        dict_end = _absolute_offset(offsets, presets_dict.end_lineno, presets_dict.end_col_offset)
        closing = source.rfind("}", dict_start, dict_end)
        if closing < 0:
            raise ValueError("Could not locate the closing brace of PRESETS.")
        prefix = source[:closing]
        if prefix and not prefix.endswith("\n"):
            prefix += "\n"
        new_source = prefix + replacement + source[closing:]
        action = "added"

    ast.parse(new_source, filename=str(path))
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(new_source, encoding="utf-8")
    tmp.replace(path)
    return action


class ScriptExecutionError(RuntimeError):
    pass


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

        self._build_ui()
        self._bind_shortcuts()
        self._load_builtin_presets_into_menu()
        self.script_text.insert("1.0", DEFAULT_SCRIPT)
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
        self.run_btn = ttk.Button(topbar, text="Run Script (F5)", command=self.run_script)
        self.run_btn.grid(row=0, column=2, padx=(0, 6))
        ttk.Button(topbar, text="Reset Output", command=self.reset_output).grid(row=0, column=3, padx=(0, 12))

        ttk.Label(topbar, text="Presets:").grid(row=0, column=4, padx=(0, 6))
        self.preset_var = tk.StringVar(value="Choose preset")
        self.preset_combo = ttk.Combobox(topbar, textvariable=self.preset_var, state="readonly", width=26)
        self.preset_combo.grid(row=0, column=5, padx=(0, 6))
        self.preset_combo.bind("<<ComboboxSelected>>", self.on_preset_selected)

        ttk.Button(topbar, text="Save Script Preset", command=self.save_preset).grid(row=0, column=6, padx=(0, 6))
        ttk.Button(topbar, text="Delete Preset", command=self.delete_preset).grid(row=0, column=7, padx=(0, 6))
        ttk.Button(
            topbar,
            text="Export Stack → degrade_presets.py",
            command=self.export_to_degrade_presets,
        ).grid(row=0, column=8, padx=(0, 12))

        self.auto_run_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(topbar, text="Auto-run after typing", variable=self.auto_run_var).grid(row=0, column=9, padx=(0, 12))

        ttk.Button(topbar, text="Copy Output → Source", command=self.copy_output_to_source).grid(row=0, column=10, padx=(0, 6))
        ttk.Button(topbar, text="Swap Views", command=self.swap_views).grid(row=0, column=11, padx=(0, 6))

        ttk.Label(topbar, text="Image:").grid(row=0, column=20, sticky="e")
        self.file_label_var = tk.StringVar(value="No file loaded")
        ttk.Label(topbar, textvariable=self.file_label_var, width=48, anchor="e").grid(row=0, column=21, sticky="e")

        content = ttk.Panedwindow(self, orient="horizontal")
        content.grid(row=1, column=0, sticky="nsew", padx=8, pady=4)

        editor_frame = ttk.Frame(content)
        editor_frame.columnconfigure(0, weight=1)
        editor_frame.rowconfigure(1, weight=1)
        content.add(editor_frame, weight=1)

        ttk.Label(editor_frame, text="Python Filter Script", font=("TkDefaultFont", 10, "bold")).grid(row=0, column=0, sticky="w")

        self.script_text = tk.Text(editor_frame, wrap="none", undo=True, font=("Consolas", 11))
        self.script_text.grid(row=1, column=0, sticky="nsew")
        self.script_text.bind("<<Modified>>", self.on_script_modified)

        x_scroll = ttk.Scrollbar(editor_frame, orient="horizontal", command=self.script_text.xview)
        x_scroll.grid(row=2, column=0, sticky="ew")
        y_scroll = ttk.Scrollbar(editor_frame, orient="vertical", command=self.script_text.yview)
        y_scroll.grid(row=1, column=1, sticky="ns")
        self.script_text.configure(xscrollcommand=x_scroll.set, yscrollcommand=y_scroll.set)

        helper = ttk.Frame(editor_frame, padding=(0, 6, 0, 0))
        helper.grid(row=3, column=0, columnspan=2, sticky="ew")
        ttk.Label(
            helper,
            text=f"Tip: assign the final result to out_img. Custom scripts are stored in {ALL_PRESETS_FILE.name} beside this app.",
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

        self._auto_run_job = None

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
            self.script_text.delete("1.0", "end")
            self.script_text.insert("1.0", BUILTIN_PRESETS[name])
            self.status_var.set(f"Loaded built-in preset: {name}")
        elif name.startswith("User: "):
            key = name.replace("User: ", "", 1)
            script = self.user_presets.get(key)
            if script is not None:
                self.script_text.delete("1.0", "end")
                self.script_text.insert("1.0", script)
                self.status_var.set(f"Loaded user preset: {key}")
        self.script_text.edit_reset()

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
        dialog.title("Export to degrade_presets.py")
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

        ttk.Label(dialog, text="Target degrade_presets.py:").grid(row=4, column=0, padx=12, pady=(10, 4), sticky="w")
        path_row = ttk.Frame(dialog)
        path_row.grid(row=5, column=0, padx=12, sticky="ew")
        path_row.columnconfigure(0, weight=1)
        ttk.Entry(path_row, textvariable=path_var).grid(row=0, column=0, sticky="ew")

        def browse():
            chosen = filedialog.asksaveasfilename(
                parent=dialog,
                title="Choose degrade_presets.py",
                initialdir=str(Path(path_var.get()).expanduser().parent),
                initialfile=Path(path_var.get()).name or "degrade_presets.py",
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
        if self.script_text.edit_modified():
            self._update_run_button_state()
            if self.auto_run_var.get() and self.src_img is not None:
                if self._auto_run_job is not None:
                    self.after_cancel(self._auto_run_job)
                self._auto_run_job = self.after(500, self.run_script)
            self.script_text.edit_modified(False)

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

        try:
            out_img, captured = self.execute_user_script(self.src_img, script)
            self.out_img = out_img
            self.out_view.set_image(self.out_img, preserve_view=True)
            self.status_var.set("Script executed successfully.")
            if captured.strip():
                self.log(captured)
            self.log("[OK] Script executed successfully.\n")
        except Exception:
            tb = traceback.format_exc()
            self.status_var.set("Script failed. See log for details.")
            self.log("[ERROR] Script failed.\n")
            self.log(tb + "\n")

    def execute_user_script(self, src_img, script):
        local_ns = {
            "src_img": src_img.copy(),
            "out_img": None,
            "Image": Image,
            "ImageFilter": ImageFilter,
            "ImageOps": ImageOps,
            "ImageEnhance": ImageEnhance,
            "ImageChops": ImageChops,
            "ImageStat": ImageStat,
            "np": np,
            "io": io,
            "random": random,
            "apply_echo_effect": apply_echo_effect,
            "apply_lighten_bloom": apply_lighten_bloom,
            "degrade_chroma": degrade_chroma,
            "apply_chroma_overshoot": apply_chroma_overshoot,
            "vertical_smear": vertical_smear,
            "horizontal_smear": horizontal_smear,
            "directional_emboss": directional_emboss,
            "directional_halo": directional_halo,
            "apply_chromatic_aberration": apply_chromatic_aberration,
            "jpeg_roundtrip": jpeg_roundtrip,
            "resize_for_degrade": resize_for_degrade,
        }

        allowed_builtins = {
            "abs": abs,
            "min": min,
            "max": max,
            "sum": sum,
            "len": len,
            "range": range,
            "enumerate": enumerate,
            "zip": zip,
            "map": map,
            "filter": filter,
            "list": list,
            "tuple": tuple,
            "dict": dict,
            "set": set,
            "float": float,
            "int": int,
            "bool": bool,
            "str": str,
            "print": print,
            "round": round,
            "sorted": sorted,
            "reversed": reversed,
            "isinstance": isinstance,
            "Exception": Exception,
        }

        stdout = io.StringIO()
        stderr = io.StringIO()
        code = compile(script, "<image-script>", "exec")
        with redirect_stdout(stdout), redirect_stderr(stderr):
            exec(code, {"__builtins__": allowed_builtins}, local_ns)

        captured = stdout.getvalue() + stderr.getvalue()

        out_img = local_ns.get("out_img")
        if out_img is None and callable(local_ns.get("process")):
            out_img = local_ns["process"](src_img.copy())

        if out_img is None:
            raise ScriptExecutionError(
                "Your script did not produce an image. Assign the result to `out_img`, or define process(src_img)."
            )

        if not isinstance(out_img, Image.Image):
            raise ScriptExecutionError("`out_img` must be a Pillow Image.")

        return out_img, captured


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
