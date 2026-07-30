import csv
import io
import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

from degrade_presets import PRESETS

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
# Echo helpers
# ---------------------------------------------------------


def place_on_canvas(img_rgba, canvas_w, canvas_h, dx):
    h, w = img_rgba.shape[:2]
    canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.float32)

    x = (canvas_w - w) // 2 + dx
    y = 0

    x0 = max(x, 0)
    y0 = max(y, 0)
    x1 = min(x + w, canvas_w)
    y1 = min(y + h, canvas_h)

    if x1 > x0 and y1 > y0:
        sx0 = x0 - x
        sy0 = y0 - y
        sx1 = sx0 + (x1 - x0)
        sy1 = sy0 + (y1 - y0)
        canvas[y0:y1, x0:x1, :] = img_rgba[sy0:sy1, sx0:sx1, :]

    return canvas



def composite_normal(top_rgb, bottom_rgb, alpha):
    return top_rgb * alpha + bottom_rgb * (1.0 - alpha)



def composite_darken(top_rgb, bottom_rgb, alpha):
    darkened = np.minimum(top_rgb, bottom_rgb)
    return darkened * alpha + bottom_rgb * (1.0 - alpha)



def apply_echo_effect(img, echo_radius, echo_opacity, darken_opacity):
    base_img = img.convert("RGBA")
    w, h = base_img.size

    base_rgba = np.array(base_img, dtype=np.float32) / 255.0
    base_canvas = place_on_canvas(base_rgba, w, h, dx=0)
    result_rgb = base_canvas[..., :3]

    small_shift = int(round(echo_radius))
    large_shift = small_shift * 2
    opacity_small = float(echo_opacity) * 0.11
    opacity_large = float(echo_opacity) * 0.035

    left_small = place_on_canvas(base_rgba, w, h, dx=-small_shift)[..., :3]
    right_small = place_on_canvas(base_rgba, w, h, dx=small_shift)[..., :3]
    left_large = place_on_canvas(base_rgba, w, h, dx=-large_shift)[..., :3]
    right_large = place_on_canvas(base_rgba, w, h, dx=large_shift)[..., :3]

    result_rgb = composite_normal(left_small, result_rgb, opacity_small)
    result_rgb = composite_normal(right_small, result_rgb, opacity_small)
    result_rgb = composite_normal(left_large, result_rgb, opacity_large)
    result_rgb = composite_normal(right_large, result_rgb, opacity_large)
    result_rgb = composite_darken(base_canvas[..., :3], result_rgb, float(darken_opacity))

    out_rgba = np.concatenate([np.clip(result_rgb, 0.0, 1.0), (base_canvas[..., 3:4] > 0).astype(np.float32)], axis=-1)
    return Image.fromarray((out_rgba * 255).astype(np.uint8), mode="RGBA").convert("RGB")


# ---------------------------------------------------------
# Filters
# ---------------------------------------------------------


def blend_lighten(base_rgb, top_rgb, alpha):
    lightened = np.maximum(base_rgb, top_rgb)
    return base_rgb * (1.0 - alpha) + lightened * alpha



def apply_lighten_bloom(img, blur_radius, strength):
    base = np.array(img.convert("RGB"), dtype=np.float32) / 255.0
    top = np.array(img.filter(ImageFilter.GaussianBlur(float(blur_radius))).convert("RGB"), dtype=np.float32) / 255.0
    out = blend_lighten(base, top, float(strength))
    out = np.clip(out, 0.0, 1.0)
    return Image.fromarray((out * 255).astype(np.uint8), mode="RGB")



def shift_channel(channel_img, axis, shift):
    if shift == 0:
        return channel_img

    arr = np.array(channel_img)
    h, w = arr.shape

    if axis == "h":
        if shift > 0:
            arr[:, shift:] = arr[:, :-shift]
            arr[:, :shift] = arr[:, [0]]
        else:
            s = -shift
            arr[:, :-s] = arr[:, s:]
            arr[:, -s:] = arr[:, [-1]]
    else:
        if shift > 0:
            arr[shift:, :] = arr[:-shift, :]
            arr[:shift, :] = arr[[0], :]
        else:
            s = -shift
            arr[:-s, :] = arr[s:, :]
            arr[-s:, :] = arr[[-1], :]

    return Image.fromarray(arr, mode="L")



def degrade_chroma(img, blur_radius, axis, shift):
    ycbcr = img.convert("YCbCr")
    y, cb, cr = ycbcr.split()
    cb = cb.filter(ImageFilter.GaussianBlur(float(blur_radius)))
    cr = cr.filter(ImageFilter.GaussianBlur(float(blur_radius)))
    cb = shift_channel(cb, axis, int(round(shift)))
    cr = shift_channel(cr, axis, int(round(shift)))
    return Image.merge("YCbCr", (y, cb, cr)).convert("RGB")



def maybe_vertical_smear(img, radius):
    arr = np.array(img).astype(np.float32)
    h, w, c = arr.shape
    radius = int(radius)
    out = np.empty_like(arr)
    for y in range(h):
        y0 = max(0, y - radius)
        y1 = min(h, y + radius + 1)
        out[y, :, :] = arr[y0:y1, :, :].mean(axis=0)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def horizontal_smear(img, radius):
    arr = np.array(img).astype(np.float32)
    h, w, c = arr.shape
    radius = int(radius)
    out = np.empty_like(arr)

    for x in range(w):
        x0 = max(0, x - radius)
        x1 = min(w, x + radius + 1)
        out[:, x, :] = arr[:, x0:x1, :].mean(axis=1)

    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def jpeg_roundtrip(img, quality):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(round(quality)), subsampling=2)
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    return out.convert("RGB")



def directional_emboss(img, direction="left", strength=0.75):
    translate_x = float(strength) * 2.0
    if direction == "right":
        translate_x = -translate_x

    base_kernel = np.zeros((5, 5), dtype=np.float32)
    base_kernel[2, :] = np.array([-5.0, -2.0, 0.0, 2.0, 5.0], dtype=np.float32)
    kernel = base_kernel if direction == "right" else -base_kernel

    arr = np.array(img).astype(np.float32)
    h, w, c = arr.shape
    pad = 2
    padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    conv = np.zeros_like(arr, dtype=np.float32)

    for dy in range(5):
        for dx in range(5):
            k = kernel[dy, dx]
            if k != 0.0:
                conv += k * padded[dy:dy + h, dx:dx + w, :]

    conv *= 0.25
    conv = np.clip(conv, -24, 24)

    out = np.clip(arr + float(strength) * conv, 0, 255).astype(np.uint8)
    out_img = Image.fromarray(out, mode="RGB")

    out_img = out_img.transform(
        out_img.size,
        Image.Transform.AFFINE,
        (1, 0, translate_x, 0, 1, 0),
        resample=Image.Resampling.BICUBIC,
    )

    return out_img



def directional_halo(img, direction="left", blur_radius=1.8, shift=2.0, strength=0.5, clip_value=24.0, darken=1.0, brighten=1.0):
    base = np.array(img).astype(np.float32)
    shifted = img.filter(ImageFilter.GaussianBlur(float(blur_radius))).transform(
        img.size,
        Image.Transform.AFFINE,
        (1, 0, float(shift) if direction == "left" else -float(shift), 0, 1, 0),
        resample=Image.Resampling.BICUBIC,
    )
    shifted_arr = np.array(shifted).astype(np.float32)
    edge = base - shifted_arr
    pos = np.clip(edge, 0.0, float(clip_value)) * float(brighten)
    neg = np.clip(edge, -float(clip_value), 0.0) * float(darken)
    out = np.clip(base + float(strength) * (pos + neg), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")



def apply_chromatic_aberration(img, channel="r", axis="x", strength=1.0, compensation_ratio=1.0 / 3.0):
    arr = np.array(img.convert("RGB"), dtype=np.uint8)
    h, w, _ = arr.shape
    idx = {"r": 0, "g": 1, "b": 2}[str(channel).lower()]

    channel_img = Image.fromarray(arr[:, :, idx], mode="L")
    s = float(strength)

    if axis == "x":
        shifted = channel_img.transform(
            channel_img.size,
            Image.Transform.AFFINE,
            (1, 0, s, 0, 1, 0),
            resample=Image.Resampling.BICUBIC,
        )
        arr[:, :, idx] = np.array(shifted, dtype=np.uint8)
        out = Image.fromarray(arr, mode="RGB")
        compensation_x = -s * float(compensation_ratio)
        return out.transform(
            out.size,
            Image.Transform.AFFINE,
            (1, 0, compensation_x, 0, 1, 0),
            resample=Image.Resampling.BICUBIC,
        )

    if axis == "y":
        shifted = channel_img.transform(
            channel_img.size,
            Image.Transform.AFFINE,
            (1, 0, 0, 0, 1, -s),
            resample=Image.Resampling.BICUBIC,
        )
        arr[:, :, idx] = np.array(shifted, dtype=np.uint8)
        out = Image.fromarray(arr, mode="RGB")
        compensation_y = s * float(compensation_ratio)
        return out.transform(
            out.size,
            Image.Transform.AFFINE,
            (1, 0, 0, 0, 1, compensation_y),
            resample=Image.Resampling.BICUBIC,
        )

    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    if axis == "z":
        sx = sy = 1.0 + s
    elif axis == "sx":
        sx, sy = 1.0 + s, 1.0
    elif axis == "sy":
        sx, sy = 1.0, 1.0 + s
    else:
        return img

    sx = max(0.05, sx)
    sy = max(0.05, sy)
    tx = cx - sx * cx
    ty = cy - sy * cy
    transformed = channel_img.transform(
        channel_img.size,
        Image.Transform.AFFINE,
        (sx, 0, tx, 0, sy, ty),
        resample=Image.Resampling.BICUBIC,
    )
    arr[:, :, idx] = np.array(transformed, dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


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
