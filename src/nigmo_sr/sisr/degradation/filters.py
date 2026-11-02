"""Shared image-degradation filters used by training and the degradation lab app.

Keep the pixel operations here so the preview app and the SISR degradation
pipeline always execute the same implementation.
"""

from __future__ import annotations

import io


import numpy as np
from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageOps


RESAMPLE_MAP = {
    "nearest": Image.Resampling.NEAREST,
    "box": Image.Resampling.BOX,
    "bilinear": Image.Resampling.BILINEAR,
    "hamming": Image.Resampling.HAMMING,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}


def place_on_canvas(img_rgba: np.ndarray, canvas_w: int, canvas_h: int, dx: int) -> np.ndarray:
    h, w = img_rgba.shape[:2]
    canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.float32)

    x = (canvas_w - w) // 2 + int(dx)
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


def composite_normal(top_rgb: np.ndarray, bottom_rgb: np.ndarray, alpha: float) -> np.ndarray:
    return top_rgb * alpha + bottom_rgb * (1.0 - alpha)


def composite_darken(top_rgb: np.ndarray, bottom_rgb: np.ndarray, alpha: float) -> np.ndarray:
    darkened = np.minimum(top_rgb, bottom_rgb)
    return darkened * alpha + bottom_rgb * (1.0 - alpha)


def apply_echo_effect(
    img: Image.Image,
    echo_radius: float = 5,
    echo_opacity: float = 1.2,
    darken_opacity: float = 0.35,
) -> Image.Image:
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

    out_rgba = np.concatenate(
        [
            np.clip(result_rgb, 0.0, 1.0),
            (base_canvas[..., 3:4] > 0).astype(np.float32),
        ],
        axis=-1,
    )
    return Image.fromarray((out_rgba * 255).astype(np.uint8), mode="RGBA").convert("RGB")


def blend_lighten(base_rgb: np.ndarray, top_rgb: np.ndarray, alpha: float) -> np.ndarray:
    lightened = np.maximum(base_rgb, top_rgb)
    return base_rgb * (1.0 - alpha) + lightened * alpha


def apply_lighten_bloom(
    img: Image.Image,
    blur_radius: float = 1.9,
    strength: float = 1.1,
) -> Image.Image:
    base = np.array(img.convert("RGB"), dtype=np.float32) / 255.0
    top = np.array(
        img.filter(ImageFilter.GaussianBlur(float(blur_radius))).convert("RGB"),
        dtype=np.float32,
    ) / 255.0
    out = blend_lighten(base, top, float(strength))
    out = np.clip(out, 0.0, 1.0)
    return Image.fromarray((out * 255).astype(np.uint8), mode="RGB")


def shift_channel(channel_img: Image.Image, axis: str, shift: float) -> Image.Image:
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


def degrade_chroma(
    img: Image.Image,
    blur_radius: float = 1.5,
    axis: str = "h",
    shift: float = 2,
) -> Image.Image:
    ycbcr = img.convert("YCbCr")
    y, cb, cr = ycbcr.split()
    cb = cb.filter(ImageFilter.GaussianBlur(float(blur_radius)))
    cr = cr.filter(ImageFilter.GaussianBlur(float(blur_radius)))
    cb = shift_channel(cb, axis, int(round(shift)))
    cr = shift_channel(cr, axis, int(round(shift)))
    return Image.merge("YCbCr", (y, cb, cr)).convert("RGB")


def apply_chroma_overshoot(
    img: Image.Image,
    edge_threshold: float = 24,
    edge_radius: float = 2.0,
    saturation_boost: float = 1.8,
) -> Image.Image:
    """Boost saturation inside a feathered luminance-edge mask."""
    base = img.convert("RGB")
    threshold = max(0, min(255, int(round(float(edge_threshold)))))
    radius = max(0.0, float(edge_radius))
    boost = max(0.0, float(saturation_boost))

    luma = ImageOps.grayscale(base)
    shifted_left = ImageChops.offset(luma, -1, 0)
    shifted_right = ImageChops.offset(luma, 1, 0)
    shifted_up = ImageChops.offset(luma, 0, -1)
    shifted_down = ImageChops.offset(luma, 0, 1)
    edges = ImageChops.lighter(
        ImageChops.lighter(
            ImageChops.difference(luma, shifted_left),
            ImageChops.difference(luma, shifted_right),
        ),
        ImageChops.lighter(
            ImageChops.difference(luma, shifted_up),
            ImageChops.difference(luma, shifted_down),
        ),
    )

    if edges.width > 2 and edges.height > 2:
        edge_pixels = edges.load()
        for x in range(edges.width):
            edge_pixels[x, 0] = 0
            edge_pixels[x, edges.height - 1] = 0
        for y in range(edges.height):
            edge_pixels[0, y] = 0
            edge_pixels[edges.width - 1, y] = 0

    mask = edges.point(lambda p: 255 if p >= threshold else 0)
    if radius > 0.0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=radius))

    saturated = ImageEnhance.Color(base).enhance(boost)
    return Image.composite(saturated, base, mask)


def vertical_smear(img: Image.Image, radius: float = 2) -> Image.Image:
    arr = np.array(img).astype(np.float32)
    h, w, c = arr.shape
    radius = int(radius)
    out = np.empty_like(arr)
    for y in range(h):
        y0 = max(0, y - radius)
        y1 = min(h, y + radius + 1)
        out[y, :, :] = arr[y0:y1, :, :].mean(axis=0)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


# Compatibility name used by the original training pipeline.
maybe_vertical_smear = vertical_smear


def horizontal_smear(img: Image.Image, radius: float = 2) -> Image.Image:
    arr = np.array(img).astype(np.float32)
    h, w, c = arr.shape
    radius = int(radius)
    out = np.empty_like(arr)

    for x in range(w):
        x0 = max(0, x - radius)
        x1 = min(w, x + radius + 1)
        out[:, x, :] = arr[:, x0:x1, :].mean(axis=1)

    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def ghost_layer(
    img: Image.Image,
    x_shift: float = 4,
    y_shift: float = 0,
    opacity: float = 0.35,
    blend_mode: str = "normal",
) -> Image.Image:
    """Overlay a shifted duplicate of the current image onto itself.

    Coordinate convention follows image coordinates:
      * positive ``x_shift`` moves the ghost right; negative moves it left
      * positive ``y_shift`` moves the ghost down; negative moves it up

    ``opacity`` is clamped to 0..1. Supported blend modes are ``normal``,
    ``darken`` and ``lighten`` (case-insensitive). Translation is applied with
    bilinear interpolation, so subpixel shifts such as ``2.25`` or ``-1.5``
    are supported. Pixels shifted outside the frame are discarded; there is no
    wraparound.
    """
    base_img = img.convert("RGB")
    base = np.array(base_img, dtype=np.float32) / 255.0
    h, w, _ = base.shape

    dx = float(x_shift)
    dy = float(y_shift)
    alpha = float(np.clip(float(opacity), 0.0, 1.0))
    mode = str(blend_mode).strip().lower()
    if mode not in {"normal", "darken", "lighten"}:
        raise ValueError(
            f"Unsupported ghost_layer blend_mode: {blend_mode!r}. "
            "Use 'normal', 'darken', or 'lighten'."
        )

    if alpha <= 0.0 or abs(dx) >= w or abs(dy) >= h:
        return Image.fromarray((base * 255.0).round().astype(np.uint8), mode="RGB")

    # Use an affine transform with bilinear resampling so fractional-pixel
    # translations produce the expected softer subpixel shift.
    affine = (1.0, 0.0, -dx, 0.0, 1.0, -dy)
    ghost_img = base_img.transform(
        base_img.size,
        Image.Transform.AFFINE,
        affine,
        resample=Image.Resampling.BILINEAR,
        fillcolor=(0, 0, 0),
    )
    mask_img = Image.new("L", base_img.size, 255).transform(
        base_img.size,
        Image.Transform.AFFINE,
        affine,
        resample=Image.Resampling.BILINEAR,
        fillcolor=0,
    )

    ghost = np.array(ghost_img, dtype=np.float32) / 255.0
    mask = (np.array(mask_img, dtype=np.float32) / 255.0)[..., None]
    effective_alpha = alpha * mask

    if mode == "normal":
        blended = ghost
    elif mode == "darken":
        blended = np.minimum(base, ghost)
    else:  # lighten
        blended = np.maximum(base, ghost)

    out = base * (1.0 - effective_alpha) + blended * effective_alpha
    return Image.fromarray(np.clip(out * 255.0, 0, 255).round().astype(np.uint8), mode="RGB")


def jpeg_roundtrip(img: Image.Image, quality: float = 65) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(round(quality)), subsampling=2)
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    return out.convert("RGB")


def directional_emboss(
    img: Image.Image,
    direction: str = "left",
    strength: float = 0.75,
) -> Image.Image:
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


def directional_halo(
    img: Image.Image,
    direction: str = "left",
    blur_radius: float = 1.8,
    shift: float = 2.0,
    strength: float = 0.5,
    clip_value: float = 24.0,
    darken: float = 1.0,
    brighten: float = 1.0,
) -> Image.Image:
    base = np.array(img).astype(np.float32)
    shifted = img.filter(
        ImageFilter.GaussianBlur(float(blur_radius))
    ).transform(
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


def apply_chromatic_aberration(
    img: Image.Image,
    channel: str = "r",
    axis: str = "x",
    strength: float = 1.0,
    compensation_ratio: float = 1.0 / 3.0,
) -> Image.Image:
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


def resize_for_degrade(
    img: Image.Image,
    scale_factor: float = 2,
    resample: str = "lanczos",
) -> Image.Image:
    """Preview the scale-factor resize represented by a degradation preset step."""
    factor = max(1, int(round(float(scale_factor))))
    name = str(resample).lower()
    if name not in RESAMPLE_MAP:
        raise ValueError(f"Unknown resize resample mode: {resample}")
    target = (
        max(1, int(round(img.width / factor))),
        max(1, int(round(img.height / factor))),
    )
    return img.resize(target, RESAMPLE_MAP[name])


__all__ = [
    "RESAMPLE_MAP",
    "apply_chroma_overshoot",
    "apply_chromatic_aberration",
    "apply_echo_effect",
    "apply_lighten_bloom",
    "degrade_chroma",
    "directional_emboss",
    "directional_halo",
    "horizontal_smear",
    "ghost_layer",
    "jpeg_roundtrip",
    "maybe_vertical_smear",
    "resize_for_degrade",
    "vertical_smear",
]
