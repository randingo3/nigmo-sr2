"""Preset-driven random degradation engine.

A preset (see ``presets/training.py``) is a list of steps. Each step names an
``op`` and its parameters; a parameter given as a ``(lo, hi)`` tuple is sampled
uniformly (ints -> randint), a list is a random choice, and ``probability``
controls whether the step runs at all.

Adding an op = one filter in ``filters.py`` + one handler in ``STEP_HANDLERS``.
"""
import random
from typing import Any, Callable, Dict, Optional, Tuple

from PIL import Image, ImageFilter

from .filters import (
    RESAMPLE_MAP,
    apply_chroma_overshoot,
    apply_chromatic_aberration,
    apply_echo_effect,
    apply_lighten_bloom,
    degrade_chroma,
    directional_emboss,
    directional_halo,
    ghost_layer,
    horizontal_smear,
    jpeg_roundtrip,
    maybe_vertical_smear,
)
from .presets.training import PRESETS

DEFAULT_SCALE_FACTOR = 2


# ---------------------------------------------------------
# Sampling
# ---------------------------------------------------------

def _sample_value(value: Any) -> Any:
    if isinstance(value, list):
        return random.choice(value)
    if isinstance(value, tuple) and len(value) == 2:
        a, b = value
        if isinstance(a, int) and isinstance(b, int):
            return random.randint(min(a, b), max(a, b))
        return random.uniform(float(a), float(b))
    return value


def _sample_step(step: Dict[str, Any]) -> Dict[str, Any]:
    sampled = {}
    for k, v in step.items():
        sampled[k] = _sample_value(v) if k != "op" else v
    return sampled


def _should_apply(step: Dict[str, Any]) -> bool:
    return random.random() <= float(step.get("probability", 1.0))


# ---------------------------------------------------------
# Step handlers: (img, step, log, ctx) -> img
# ---------------------------------------------------------

def _op(log: Dict[str, Any], text: str):
    log.setdefault("ops", []).append(text)


def _gaussian_blur(img, s, log, ctx):
    _op(log, f"gaussian_blur({s['radius']})")
    return img.filter(ImageFilter.GaussianBlur(float(s["radius"])))


def _unsharp_mask(img, s, log, ctx):
    _op(log, f"unsharp_mask({s['radius']},{s['percent']},{s['threshold']})")
    return img.filter(ImageFilter.UnsharpMask(radius=float(s["radius"]), percent=int(round(s["percent"])),
                                              threshold=int(round(s["threshold"]))))


def _lighten_bloom(img, s, log, ctx):
    _op(log, f"lighten_bloom({s['blur_radius']},{s['strength']})")
    return apply_lighten_bloom(img, s["blur_radius"], s["strength"])


def _echo(img, s, log, ctx):
    _op(log, "echo")
    return apply_echo_effect(img, s["echo_radius"], s["echo_opacity"], s["darken_opacity"])


def _emboss(img, s, log, ctx):
    _op(log, f"emboss({s['direction']},{s['strength']})")
    return directional_emboss(img, direction=s["direction"], strength=s["strength"])


def _directional_halo(img, s, log, ctx):
    _op(log, f"directional_halo({s['direction']})")
    return directional_halo(
        img,
        direction=s.get("direction", "left"),
        blur_radius=s.get("blur_radius", 1.8),
        shift=s.get("shift", 2.0),
        strength=s.get("strength", 0.5),
        clip_value=s.get("clip_value", 24.0),
        darken=s.get("darken", 1.0),
        brighten=s.get("brighten", 1.0),
    )


def _resize_target(img: Image.Image, step: Dict[str, Any], out_size, default_scale: int) -> Tuple[int, int]:
    if out_size is not None:
        return (int(out_size[0]), int(out_size[1]))
    if "size" in step:
        return tuple(step["size"])
    scale_factor = float(step.get("scale_factor", default_scale))
    return (max(1, int(round(img.size[0] / scale_factor))), max(1, int(round(img.size[1] / scale_factor))))


def _resize(img, s, log, ctx):
    target = _resize_target(img, s, ctx["out_size"], ctx["scale_factor"])
    resample_name = str(s.get("resample", "lanczos")).lower()
    log["downscale_width"], log["downscale_height"] = target
    log["resize_resample"] = resample_name
    _op(log, f"resize({target[0]}x{target[1]},{resample_name})")
    return img.resize(target, RESAMPLE_MAP[resample_name])


def _chroma(img, s, log, ctx):
    _op(log, f"chroma({s['axis']},{s['shift']})")
    return degrade_chroma(img, s["blur_radius"], s["axis"], s["shift"])


def _chroma_overshoot(img, s, log, ctx):
    _op(log, f"chroma_overshoot({s['edge_threshold']},{s['edge_radius']},{s['saturation_boost']})")
    return apply_chroma_overshoot(
        img,
        edge_threshold=s.get("edge_threshold", 24),
        edge_radius=s.get("edge_radius", 2.0),
        saturation_boost=s.get("saturation_boost", 1.8),
    )


def _chromatic_aberration(img, s, log, ctx):
    _op(log, f"chromatic_aberration({s['channel']},{s['axis']},{s['strength']})")
    return apply_chromatic_aberration(
        img,
        channel=s.get("channel", "r"),
        axis=s.get("axis", "x"),
        strength=s.get("strength", 1.0),
        compensation_ratio=s.get("compensation_ratio", 1.0 / 3.0),
    )


def _vertical_smear(img, s, log, ctx):
    _op(log, f"vertical_smear({s['radius']})")
    return maybe_vertical_smear(img, s.get("radius", 1))


def _horizontal_smear(img, s, log, ctx):
    _op(log, f"horizontal_smear({s['radius']})")
    return horizontal_smear(img, s.get("radius", 1))


def _ghost_layer(img, s, log, ctx):
    _op(log, f"ghost_layer({s.get('x_shift', 4)},{s.get('y_shift', 0)},"
             f"{s.get('opacity', 0.35)},{s.get('blend_mode', 'normal')})")
    return ghost_layer(img, x_shift=s.get("x_shift", 4), y_shift=s.get("y_shift", 0),
                       opacity=s.get("opacity", 0.35), blend_mode=s.get("blend_mode", "normal"))


def _box_blur(img, s, log, ctx):
    _op(log, f"box_blur({s['radius']})")
    return img.filter(ImageFilter.BoxBlur(float(s["radius"])))


def _median(img, s, log, ctx):
    size = int(round(s.get("size", 3))) | 1  # median size must be odd
    _op(log, f"median({size})")
    return img.filter(ImageFilter.MedianFilter(size))


def _jpeg(img, s, log, ctx):
    log["jpeg_quality"] = int(round(s["quality"]))
    _op(log, f"jpeg({log['jpeg_quality']})")
    return jpeg_roundtrip(img, s["quality"])


STEP_HANDLERS: Dict[str, Callable] = {
    "gaussian_blur": _gaussian_blur,
    "unsharp_mask": _unsharp_mask,
    "lighten_bloom": _lighten_bloom,
    "echo": _echo,
    "emboss": _emboss,
    "directional_halo": _directional_halo,
    "resize": _resize,
    "chroma": _chroma,
    "chroma_overshoot": _chroma_overshoot,
    "chromatic_aberration": _chromatic_aberration,
    "vertical_smear": _vertical_smear,
    "horizontal_smear": _horizontal_smear,
    "ghost_layer": _ghost_layer,
    "jpeg": _jpeg,
    "box_blur": _box_blur,
    "median": _median,
}


def apply_step(img: Image.Image, step: Dict[str, Any], log: Dict[str, Any],
               out_size: Optional[Tuple[int, int]] = None,
               scale_factor: int = DEFAULT_SCALE_FACTOR) -> Image.Image:
    """Apply one already-sampled step. ``out_size`` only affects ``resize``."""
    handler = STEP_HANDLERS.get(step["op"])
    if handler is None:
        raise ValueError(f"Unknown preset op: {step['op']}")
    return handler(img, step, log, {"out_size": out_size, "scale_factor": scale_factor})


# ---------------------------------------------------------
# Preset runner
# ---------------------------------------------------------

def choose_preset(preset_name: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
    if preset_name is None:
        preset_name = random.choice(list(PRESETS.keys()))
    if preset_name not in PRESETS:
        raise KeyError(f"Unknown preset: {preset_name}")
    return preset_name, PRESETS[preset_name]


def run_preset(img: Image.Image, preset_name: Optional[str] = None,
               out_size: Optional[Tuple[int, int]] = None,
               scale_factor: int = DEFAULT_SCALE_FACTOR):
    """Run a (random or named) preset. Returns ``(rgb_image, log_dict)``.

    With ``out_size`` the result is exactly that size; otherwise a preset without
    a resize step is downscaled by ``scale_factor``.
    """
    log: Dict[str, Any] = {}
    chosen_name, preset = choose_preset(preset_name)
    log["preset"] = chosen_name

    resize_seen = False
    for raw_step in preset["steps"]:
        if not _should_apply(raw_step):
            continue
        step = _sample_step(raw_step)
        is_resize = step["op"] == "resize"
        img = apply_step(img, step, log, out_size if is_resize else None, scale_factor)
        resize_seen = resize_seen or is_resize

    if out_size is not None and (img.size != tuple(out_size)):
        img = img.resize(tuple(out_size), Image.Resampling.LANCZOS)
        log["forced_final_resize"] = f"{out_size[0]}x{out_size[1]}"
    elif not resize_seen and out_size is None:
        target = (max(1, img.size[0] // scale_factor), max(1, img.size[1] // scale_factor))
        img = img.resize(target, Image.Resampling.LANCZOS)
        log["forced_final_resize"] = f"{target[0]}x{target[1]}"

    log["op_order"] = "->".join(log.get("ops", []))
    return img.convert("RGB"), log


def degrade_for_sisr(base_img: Image.Image, out_size: Tuple[int, int], preset_name: Optional[str] = None):
    img, _ = run_preset(base_img.convert("RGB"), preset_name=preset_name, out_size=out_size)
    return img


# Old private names, kept for anything that imported them.
_choose_preset = choose_preset
_run_preset = run_preset
