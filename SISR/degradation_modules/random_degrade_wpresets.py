import csv
import io
import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

from .degrade_presets import PRESETS

INPUT_PATH = "min_000001.png"
OUTPUT_PATTERN = "output_{:02d}.jpg"
NUM_VARIATIONS = 25
LOG_PATH = "degrade_log.csv"
DEFAULT_SCALE_FACTOR = 2


# ---------------------------------------------------------
# Sampling / utilities
# ---------------------------------------------------------

RESAMPLE_MAP = {
    "nearest": Image.Resampling.NEAREST,
    "box": Image.Resampling.BOX,
    "bilinear": Image.Resampling.BILINEAR,
    "hamming": Image.Resampling.HAMMING,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}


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
# Shared filters
# ---------------------------------------------------------

from .degrade_filters import (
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
    maybe_vertical_smear,
    vertical_smear,
)


# ---------------------------------------------------------
# Preset engine
# ---------------------------------------------------------


def _resize_with_step(img: Image.Image, step: Dict[str, Any], out_size: Optional[Tuple[int, int]]) -> Tuple[Image.Image, Tuple[int, int], str]:
    if out_size is not None:
        target = (int(out_size[0]), int(out_size[1]))
    elif "size" in step:
        target = tuple(step["size"])
    else:
        scale_factor = int(step.get("scale_factor", DEFAULT_SCALE_FACTOR))
        target = (max(1, int(round(img.size[0] / scale_factor))), max(1, int(round(img.size[1] / scale_factor))))

    resample_name = str(step.get("resample", "lanczos")).lower()
    resample = RESAMPLE_MAP[resample_name]
    return img.resize(target, resample), target, resample_name



def apply_step(img: Image.Image, step: Dict[str, Any], log: Dict[str, Any], out_size: Optional[Tuple[int, int]] = None) -> Image.Image:
    op = step["op"]

    if op == "gaussian_blur":
        log.setdefault("ops", []).append(f"gaussian_blur({step['radius']})")
        return img.filter(ImageFilter.GaussianBlur(float(step["radius"])))

    if op == "unsharp_mask":
        log.setdefault("ops", []).append(f"unsharp_mask({step['radius']},{step['percent']},{step['threshold']})")
        return img.filter(ImageFilter.UnsharpMask(radius=float(step["radius"]), percent=int(round(step["percent"])), threshold=int(round(step["threshold"]))))

    if op == "lighten_bloom":
        log.setdefault("ops", []).append(f"lighten_bloom({step['blur_radius']},{step['strength']})")
        return apply_lighten_bloom(img, step["blur_radius"], step["strength"])

    if op == "echo":
        log.setdefault("ops", []).append("echo")
        return apply_echo_effect(img, step["echo_radius"], step["echo_opacity"], step["darken_opacity"])

    if op == "emboss":
        log.setdefault("ops", []).append(f"emboss({step['direction']},{step['strength']})")
        return directional_emboss(img, direction=step["direction"], strength=step["strength"])

    if op == "directional_halo":
        log.setdefault("ops", []).append(f"directional_halo({step['direction']})")
        return directional_halo(
            img,
            direction=step.get("direction", "left"),
            blur_radius=step.get("blur_radius", 1.8),
            shift=step.get("shift", 2.0),
            strength=step.get("strength", 0.5),
            clip_value=step.get("clip_value", 24.0),
            darken=step.get("darken", 1.0),
            brighten=step.get("brighten", 1.0),
        )

    if op == "resize":
        out, target, resample_name = _resize_with_step(img, step, out_size)
        log["downscale_width"], log["downscale_height"] = target
        log["resize_resample"] = resample_name
        log.setdefault("ops", []).append(f"resize({target[0]}x{target[1]},{resample_name})")
        return out

    if op == "chroma":
        log.setdefault("ops", []).append(f"chroma({step['axis']},{step['shift']})")
        return degrade_chroma(img, step["blur_radius"], step["axis"], step["shift"])

    if op == "chroma_overshoot":
        log.setdefault("ops", []).append(
            f"chroma_overshoot({step['edge_threshold']},{step['edge_radius']},{step['saturation_boost']})"
        )
        return apply_chroma_overshoot(
            img,
            edge_threshold=step.get("edge_threshold", 24),
            edge_radius=step.get("edge_radius", 2.0),
            saturation_boost=step.get("saturation_boost", 1.8),
        )

    if op == "chromatic_aberration":
        log.setdefault("ops", []).append(f"chromatic_aberration({step['channel']},{step['axis']},{step['strength']})")
        return apply_chromatic_aberration(
            img,
            channel=step.get("channel", "r"),
            axis=step.get("axis", "x"),
            strength=step.get("strength", 1.0),
            compensation_ratio=step.get("compensation_ratio", 1.0 / 3.0),
        )

    if op == "vertical_smear":
        log.setdefault("ops", []).append(f"vertical_smear({step['radius']})")
        return maybe_vertical_smear(img, step.get("radius", 1))
    
    if op == "horizontal_smear":
        log.setdefault("ops", []).append(f"horizontal_smear({step['radius']})")
        return horizontal_smear(img, step.get("radius", 1))

    if op == "jpeg":
        log["jpeg_quality"] = int(round(step["quality"]))
        log.setdefault("ops", []).append(f"jpeg({log['jpeg_quality']})")
        return jpeg_roundtrip(img, step["quality"])

    raise ValueError(f"Unknown preset op: {op}")



def _choose_preset(preset_name: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
    if preset_name is None:
        preset_name = random.choice(list(PRESETS.keys()))
    if preset_name not in PRESETS:
        raise KeyError(f"Unknown preset: {preset_name}")
    return preset_name, PRESETS[preset_name]



def _run_preset(img: Image.Image, preset_name: Optional[str] = None, out_size: Optional[Tuple[int, int]] = None):
    log: Dict[str, Any] = {}
    chosen_name, preset = _choose_preset(preset_name)
    log["preset"] = chosen_name

    resize_seen = False
    for raw_step in preset["steps"]:
        if not _should_apply(raw_step):
            continue
        step = _sample_step(raw_step)
        img = apply_step(img, step, log, out_size if step["op"] == "resize" else None)
        if step["op"] == "resize":
            resize_seen = True

    if out_size is not None and (img.size != tuple(out_size)):
        img = img.resize(tuple(out_size), Image.Resampling.LANCZOS)
        log["forced_final_resize"] = f"{out_size[0]}x{out_size[1]}"
    elif not resize_seen and out_size is None:
        scale_factor = DEFAULT_SCALE_FACTOR
        target = (max(1, img.size[0] // scale_factor), max(1, img.size[1] // scale_factor))
        img = img.resize(target, Image.Resampling.LANCZOS)
        log["forced_final_resize"] = f"{target[0]}x{target[1]}"

    log["op_order"] = "->".join(log.get("ops", []))
    return img.convert("RGB"), log


# ---------------------------------------------------------
# Public API
# ---------------------------------------------------------


def process_once(base_img: Image.Image, out_filename: str, preset_name: Optional[str] = None, scale_factor: Optional[int] = None):
    img = base_img.convert("RGB")
    global DEFAULT_SCALE_FACTOR
    old_scale = DEFAULT_SCALE_FACTOR
    if scale_factor is not None:
        DEFAULT_SCALE_FACTOR = int(scale_factor)
    try:
        img, params = _run_preset(img, preset_name=preset_name, out_size=None)
    finally:
        DEFAULT_SCALE_FACTOR = old_scale
    params["output_file"] = out_filename
    return img, params



def degrade_for_sisr(base_img: Image.Image, out_size: Tuple[int, int], preset_name: Optional[str] = None):
    img = base_img.convert("RGB")
    img, _ = _run_preset(img, preset_name=preset_name, out_size=out_size)
    return img



def main():
    base_img = Image.open(INPUT_PATH).convert("RGB")
    all_param_dicts = []

    for i in range(NUM_VARIATIONS):
        out_filename = OUTPUT_PATTERN.format(i)
        img, params = process_once(base_img, out_filename)
        img.save(out_filename, format="JPEG", quality=95)
        print("Saved", out_filename)
        all_param_dicts.append(params)

    all_keys = set()
    for d in all_param_dicts:
        all_keys.update(d.keys())
    preferred_order = [
        "output_file",
        "preset",
        "downscale_width",
        "downscale_height",
        "resize_resample",
        "jpeg_quality",
        "op_order",
    ]
    for k in preferred_order:
        all_keys.discard(k)
    header = preferred_order + sorted(all_keys)

    with open(LOG_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        for d in all_param_dicts:
            writer.writerow(d)

    print(f"Logged parameters for {len(all_param_dicts)} images to {LOG_PATH}")


if __name__ == "__main__":
    main()
