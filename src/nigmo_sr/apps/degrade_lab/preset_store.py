"""Lab preset storage: built-in scripts and the user's saved scripts.

User scripts live in ``sisr/degradation/presets/lab_scripts.py`` (a literal
dict), read with ``ast`` rather than executed.
"""
import ast
from pathlib import Path

from ...sisr.degradation.presets import lab_scripts_path, training_presets_path

CONFIG_DIR = Path.home() / ".image_script_lab"
LEGACY_PRESETS_FILE = CONFIG_DIR / "presets.json"
ALL_PRESETS_FILE = lab_scripts_path()
DEFAULT_DEGRADE_PRESETS_FILE = training_presets_path()

DEFAULT_SCRIPT = """# `src_img` is the opened Pillow image.
# Create `out_img` as your result.
# Useful names already available:
#   Image, ImageFilter, ImageOps, ImageEnhance, ImageChops, ImageStat, np
#   apply_echo_effect, apply_lighten_bloom, degrade_chroma, apply_chroma_overshoot,
#   vertical_smear, horizontal_smear, directional_emboss, directional_halo,
#   apply_chromatic_aberration, ghost_layer, jpeg_roundtrip, resize_for_degrade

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
    "Ghost Layer": "out_img = ghost_layer(src_img, x_shift=6, y_shift=0, opacity=0.35, blend_mode='normal')\n",
    "Vertical Smear": "out_img = vertical_smear(src_img, radius=2)\n",
    "Directional Emboss Left": "out_img = directional_emboss(src_img, direction='left', strength=0.6)\n",
    "Directional Emboss Right": "out_img = directional_emboss(src_img, direction='right', strength=0.6)\n",
    "Resize for Degrade (2x)": "out_img = resize_for_degrade(src_img, scale_factor=2, resample='lanczos')\n",
    "JPEG Roundtrip": "out_img = jpeg_roundtrip(src_img, quality=65)\n",
    "Degrade Stack": "img = apply_echo_effect(src_img, echo_radius=5, echo_opacity=1.15, darken_opacity=0.25)\nimg = apply_lighten_bloom(img, blur_radius=1.8, strength=1.0)\nimg = directional_emboss(img, direction='right', strength=0.5)\nimg = degrade_chroma(img, blur_radius=1.25, axis='h', shift=2)\nout_img = jpeg_roundtrip(img, quality=72)\n",
}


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


def _write_all_presets(path, presets, app_name="Image Script Lab"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f'"""Custom presets saved by {app_name}.\n\n',
        f"The values are executable {app_name} filter scripts. This file is read\n",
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
