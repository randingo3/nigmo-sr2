import io
import csv
import random

import numpy as np
from PIL import Image, ImageFilter

INPUT_PATH = "HR images_00001.png"
OUTPUT_PATTERN = "output_{:02d}.jpg"
NUM_VARIATIONS = 50
LOG_PATH = "degrade_log.csv"
LR_HEIGHT = 540
LR_WIDTH = 720

# ---------------------------------------------------------
# Echo artefact helpers
# ---------------------------------------------------------


def place_on_canvas(img_rgba, canvas_w, canvas_h, dx):
    """
    Return a float32 array (H, W, 4) with img pasted and shifted by dx.
    """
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
    """
    Photoshop-style 'Normal' blend for fully opaque bottom layer,
    where `alpha` is the layer opacity (scalar in [0,1]).
    """
    return top_rgb * alpha + bottom_rgb * (1.0 - alpha)


def composite_darken(top_rgb, bottom_rgb, alpha):
    """
    Photoshop-style 'Darken' blend with layer opacity.
    """
    darkened = np.minimum(top_rgb, bottom_rgb)
    return darkened * alpha + bottom_rgb * (1.0 - alpha)


def apply_echo_effect(img, echo_radius, echo_opacity, darken_opacity):
    """
    Apply the spatial horizontal ghosting/echo artefact.

    echo_radius:    int in [3, 6]
    echo_opacity:   float in [0, 2]
    darken_opacity: float in [0, 1]
    """
    base_img = img.convert("RGBA")
    w, h = base_img.size

    base_rgba = np.array(base_img, dtype=np.float32) / 255.0

    canvas_w = w
    canvas_h = h

    # Shifts
    small_shift = echo_radius
    large_shift = echo_radius * 2

    # Opacities
    opacity_small = echo_opacity * 0.11   # ≈ 11% per side
    opacity_large = echo_opacity * 0.035  # ≈ 3.5% per side

    # Base canvas
    base_canvas = place_on_canvas(base_rgba, canvas_w, canvas_h, dx=0)
    result_rgb = base_canvas[..., :3]

    # Shifted copies
    left_small = place_on_canvas(base_rgba, canvas_w, canvas_h, dx=-small_shift)[..., :3]
    right_small = place_on_canvas(base_rgba, canvas_w, canvas_h, dx=small_shift)[..., :3]
    left_large = place_on_canvas(base_rgba, canvas_w, canvas_h, dx=-large_shift)[..., :3]
    right_large = place_on_canvas(base_rgba, canvas_w, canvas_h, dx=large_shift)[..., :3]

    # Stack echoes
    result_rgb = composite_normal(left_small, result_rgb, opacity_small)
    result_rgb = composite_normal(right_small, result_rgb, opacity_small)
    result_rgb = composite_normal(left_large, result_rgb, opacity_large)
    result_rgb = composite_normal(right_large, result_rgb, opacity_large)

    # Darken pass
    base_rgb = base_canvas[..., :3]
    result_rgb = composite_darken(base_rgb, result_rgb, darken_opacity)

    # Alpha: 1 where base exists, 0 otherwise
    base_alpha = base_canvas[..., 3:4]
    out_alpha = (base_alpha > 0).astype(np.float32)

    out_rgba = np.concatenate(
        [np.clip(result_rgb, 0.0, 1.0), out_alpha],
        axis=-1,
    )

    out_img = Image.fromarray((out_rgba * 255).astype(np.uint8), mode="RGBA")
    return out_img.convert("RGB")


# ---------------------------------------------------------
# Blur / Sharpen utilities (with logging)
# ---------------------------------------------------------


def random_blur(img, log, label, min_radius=0.2, max_radius=1.5):
    r = random.uniform(min_radius, max_radius)
    log[f"{label}_blur_radius"] = r
    if r < 0.25:
        log[f"{label}_blur_effective"] = False
        return img
    log[f"{label}_blur_effective"] = True
    return img.filter(ImageFilter.GaussianBlur(r))


def random_sharpen(
    img,
    log,
    label,
    min_amount=50,
    max_amount=100,
    min_radius=0.6,
    max_radius=1.6,
):
    amount = int(random.uniform(min_amount, max_amount))  # <-- int for percent
    radius = random.uniform(min_radius, max_radius)
    threshold = random.randint(0, 4)

    log[f"{label}_sharpen_amount"] = amount
    log[f"{label}_sharpen_radius"] = radius
    log[f"{label}_sharpen_threshold"] = threshold

    return img.filter(
        ImageFilter.UnsharpMask(radius=radius, percent=amount, threshold=threshold)
    )

# ---------------------------------------------------------
# Edge lighten (with logging)
# ---------------------------------------------------------

def blend_lighten(base_rgb, top_rgb, alpha):
    """
    Photoshop 'Lighten' blend: per-channel max(base, top),
    then mix with original by alpha (0..1).
    """
    lightened = np.maximum(base_rgb, top_rgb)
    return base_rgb * (1.0 - alpha) + lightened * alpha


def apply_lighten_bloom(img, log):
    """
    "Lighten" overlay on itself, using a blurred copy.
    Intended to brighten dark edges / reduce apparent edge strength.
    Logs strength + blur radius.
    """
    # activation handled outside; this applies it once

    blur_radius = random.uniform(1.6, 2.2)
    strength = random.uniform(0.75, 1.55)  # how much of the lighten result to mix in

    log["pre_lighten_blur_radius"] = blur_radius
    log["pre_lighten_strength"] = strength

    # Work in float RGB [0..1]
    base = np.array(img.convert("RGB"), dtype=np.float32) / 255.0
    blurred_img = img.filter(ImageFilter.GaussianBlur(blur_radius))
    top = np.array(blurred_img.convert("RGB"), dtype=np.float32) / 255.0

    out = blend_lighten(base, top, strength)
    out = np.clip(out, 0.0, 1.0)

    return Image.fromarray((out * 255).astype(np.uint8), mode="RGB")



def apply_pre_ops(img, log):
    """
    Pre-operations: echo + subtle blur + oversharpen
    + optional 'lighten bloom' (rare/occasional)
    in a random order.
    """

    # Sample echo parameters once per image
    echo_radius = random.randint(4, 6)
    echo_opacity = random.uniform(1.0, 1.5)
    darken_opacity = random.uniform(0.0, 1.0)

    log["echo_radius"] = echo_radius
    log["echo_opacity"] = echo_opacity
    log["darken_opacity"] = darken_opacity

    # Build pre-op list
    ops = ["echo", "blur", "sharpen"]

    # Optional lighten op (occasionally)
    lighten_on = (random.random() < 0.80)  # tweak probability here
    log["pre_lighten_applied"] = bool(lighten_on)
    if lighten_on:
        ops.append("lighten")

    random.shuffle(ops)
    log["pre_op_order"] = "->".join(ops)

    for op in ops:
        if op == "blur":
            img = random_blur(
                img,
                log,
                label="pre",
                min_radius=0.3,
                max_radius=1.2,
            )
        elif op == "sharpen":
            img = random_sharpen(
                img,
                log,
                label="pre",
                min_amount=80,
                max_amount=180,
                min_radius=0.7,
                max_radius=1.5,
            )
        elif op == "echo":
            img = apply_echo_effect(img, echo_radius, echo_opacity, darken_opacity)
        elif op == "lighten":
            img = apply_lighten_bloom(img, log)

    return img


def apply_post_ops(img, log):
    """
    Post-operations: blur + sharpen after JPEG, random order, subtle.
    """
    if random.random() < 0.5:
        ops = ("blur", "sharpen")
    else:
        ops = ("sharpen", "blur")
    log["post_op_order"] = "->".join(ops)

    for op in ops:
        if op == "blur":
            img = random_blur(
                img,
                log,
                label="post",
                min_radius=0.2,
                max_radius=0.85,
            )
        else:
            img = random_sharpen(
                img,
                log,
                label="post",
                min_amount=60,
                max_amount=100,
                min_radius=0.5,
                max_radius=1.2,
            )
    return img


# ---------------------------------------------------------
# Chroma degradation (with logging)
# ---------------------------------------------------------


def shift_channel(channel_img, axis, shift):
    """
    Shift a single-channel PIL 'L' image horizontally or vertically
    without wraparound (edges are extended).
    """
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
    else:  # 'v'
        if shift > 0:
            arr[shift:, :] = arr[:-shift, :]
            arr[:shift, :] = arr[[0], :]
        else:
            s = -shift
            arr[:-s, :] = arr[s:, :]
            arr[-s:, :] = arr[[-1], :]

    return Image.fromarray(arr, mode="L")


def degrade_chroma(img, log):
    """
    Blur chroma channels and shift them either horizontally OR vertically.
    """
    ycbcr = img.convert("YCbCr")
    y, cb, cr = ycbcr.split()

    # Chroma blur
    blur_radius = random.uniform(0.6, 2.5)
    log["chroma_blur_radius"] = blur_radius
    cb = cb.filter(ImageFilter.GaussianBlur(blur_radius))
    cr = cr.filter(ImageFilter.GaussianBlur(blur_radius))

    axis = random.choice(["h", "v"])
    log["chroma_shift_axis"] = axis

    h, w = img.size[1], img.size[0]
    max_shift = 3
    shift = random.randint(-max_shift, max_shift)
    #if shift == 0:
        #shift = 1 if random.random() < 0.5 else -1
    log["chroma_shift_pixels"] = shift

    cb = shift_channel(cb, axis, shift)
    cr = shift_channel(cr, axis, shift)

    degraded = Image.merge("YCbCr", (y, cb, cr)).convert("RGB")
    return degraded


# ---------------------------------------------------------
# Vertical smear (with logging)
# ---------------------------------------------------------


def maybe_vertical_smear(img, log, probability=0.10):
    """
    Rare global vertical blur (vertical-only box blur),
    implemented via NumPy to avoid Pillow Kernel issues.
    """
    if random.random() > probability:
        log["vertical_smear_applied"] = False
        return img

    log["vertical_smear_applied"] = True

    arr = np.array(img).astype(np.float32)  # H x W x C
    h, w, c = arr.shape

    # Choose a small vertical kernel: size 3, 5, or 7
    radius = random.choice([1, 2, 3])      # 1 -> 3x3, 2 -> 5x5, 3 -> 7x7 vertically
    kernel_size = 2 * radius + 1

    log["vertical_smear_radius"] = radius
    log["vertical_smear_kernel_size"] = kernel_size

    out = np.empty_like(arr)

    # Vertical box blur: each row is the average of its vertical neighbourhood
    for y in range(h):
        y0 = max(0, y - radius)
        y1 = min(h, y + radius + 1)
        out[y, :, :] = arr[y0:y1, :, :].mean(axis=0)

    out = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


# ---------------------------------------------------------
# JPEG compression (with logging)
# ---------------------------------------------------------


def apply_jpeg_compression(img, log, q_min=50, q_max=100):
    """
    Apply a single JPEG encode/decode cycle with random quality.
    """
    quality = random.randint(q_min, q_max)
    log["jpeg_quality"] = quality

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, subsampling=2)
    buf.seek(0)
    compressed = Image.open(buf)
    compressed.load()
    return compressed.convert("RGB")


def maybe_emboss(img, log, probability=0.5):
    """
    Optional directional emboss-style sharpening after JPEG.
    - 50% chance
    - Horizontal (90° / 270°) only: 'left' or 'right'
    - Slightly wider radius (5x5) and softer contrast.
    """
    if random.random() > probability:
        log["emboss_applied"] = False
        return img

    log["emboss_applied"] = True

    # Direction and strength
    direction = random.choice(["left", "right"])
    # Lower strength range than before (softer effect)
    strength = random.uniform(0.45, 0.75)

    log["emboss_direction"] = direction
    log["emboss_strength"] = strength

    # 5x5 horizontal kernel for a thicker edge band:
    # center row = [-2 -1 0 1 2], others 0
    base_kernel = np.zeros((5, 5), dtype=np.float32)
    base_kernel[2, :] = np.array([-5.0, -2.0, 0.0, 2.0, 5.0], dtype=np.float32)

    # Flip sign for opposite light direction:
    #   "right"  -> right side brighter, left darker
    #   "left"   -> left side brighter, right darker
    if direction == "right":
        kernel = base_kernel
    else:  # "left"
        kernel = -base_kernel

    arr = np.array(img).astype(np.float32)  # H x W x C
    h, w, c = arr.shape

    # Pad by 2px border (because kernel is 5x5)
    pad = 2
    padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")

    # Convolve each channel with 5x5 kernel
    conv = np.zeros_like(arr, dtype=np.float32)
    for dy in range(5):
        for dx in range(5):
            k = kernel[dy, dx]
            if k == 0.0:
                continue
            conv += k * padded[dy:dy + h, dx:dx + w, :]

    # Soften the edge map:
    #  - scale it down a bit
    #  - clamp extremes so we don't get huge bright/dark halos
    conv *= 0.25              # global scaling of the edge strength
    conv = np.clip(conv, -24, 24)  # limit halo intensity

    # Overlay edge signal onto original (no grey emboss base)
    out = arr + strength * conv
    out = np.clip(out, 0, 255).astype(np.uint8)

    return Image.fromarray(out, mode="RGB")
# ---------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------


def process_once(base_img, out_filename):
    params = {}
    params["output_file"] = out_filename

    # 1) Pre-ops now include echo + blur + sharpen in random order
    img = apply_pre_ops(base_img, params)

    img = maybe_vertical_smear(img, params, probability=0.30)
    img = maybe_emboss(img, params, probability=0.5)
    # 2) Downscale to 960x540
    img = img.resize((LR_WIDTH, LR_HEIGHT), Image.LANCZOS)
    params["downscale_width"] = LR_WIDTH
    params["downscale_height"] = LR_HEIGHT

    # 3) Degraded chroma (blur + H/V shift)
    img = degrade_chroma(img, params)

    # 4) Random vertical blur (global, subtle, using your latest numpy version)
    #img = maybe_vertical_smear(img, params, probability=0.10)

    # 5) JPEG compression
    chance = random.randint(0, 9)
    if chance < 5:
        img = apply_jpeg_compression(img, params, q_min=50, q_max=100)
    else: pass

    # 6) Post blur / sharpen after JPEG
    img = apply_post_ops(img, params)

    return img, params

# ---------------------------------------------------------
# SISR helper: generic degradation to arbitrary LR size
# ---------------------------------------------------------

def degrade_for_sisr(base_img, out_size):
    """
    Apply the same pipeline as process_once(), but with a generic
    target size driven by the training params instead of 960x540.
    
    base_img : PIL.Image (RGB or convertible)
    out_size : (width, height) for the LR output
    """
    # Ensure RGB
    img = base_img.convert("RGB")
    params = {}

    # 1) Pre-ops: echo + blur + sharpen (random order)
    img = apply_pre_ops(img, params)

    # 2) Vertical smear + emboss (same as your current process_once order)
    img = maybe_vertical_smear(img, params, probability=0.30)
    img = maybe_emboss(img, params, probability=0.0)

    # 3) Downscale to the requested LR size
    out_w, out_h = out_size
    img = img.resize((out_w, out_h), Image.LANCZOS)
    params["downscale_width"] = out_w
    params["downscale_height"] = out_h

    # 4) Chroma degradation
    img = degrade_chroma(img, params)

    # 5) JPEG compression (same 50% chance)
    chance = random.randint(0, 9)
    if chance < 5:
        img = apply_jpeg_compression(img, params, q_min=50, q_max=100)
    # else: no JPEG

    # 6) Post blur / sharpen
    img = apply_post_ops(img, params)

    return img

def main():
    # Load input and normalise to 1920x1080
    base_img = Image.open(INPUT_PATH).convert("RGB")
    if base_img.size != (1920, 1080):
        base_img = base_img.resize((1920, 1080), Image.LANCZOS)

    all_param_dicts = []

    for i in range(NUM_VARIATIONS):
        out_filename = OUTPUT_PATTERN.format(i)
        img, params = process_once(base_img, out_filename)
        img.save(out_filename, format="JPEG", quality=95)
        print("Saved", out_filename)
        all_param_dicts.append(params)

    # -------------------------------
    # Write CSV log
    # -------------------------------
    # Collect all keys across all runs so we always have a consistent header
    all_keys = set()
    for d in all_param_dicts:
        all_keys.update(d.keys())
    # fixed order for some keys, then the rest sorted
    preferred_order = [
        "output_file",
        "echo_radius",
        "echo_opacity",
        "darken_opacity",
        "pre_op_order",
        "pre_lighten_applied",
        "pre_lighten_blur_radius",
        "pre_lighten_strength",
        "pre_blur_radius",
        "pre_blur_effective",
        "pre_sharpen_amount",
        "pre_sharpen_radius",
        "pre_sharpen_threshold",
        "downscale_width",
        "downscale_height",
        "chroma_blur_radius",
        "chroma_shift_axis",
        "chroma_shift_pixels",
        "vertical_smear_applied",
        "vertical_smear_band_height",
        "vertical_smear_start_y",
        "vertical_smear_smear_len",
        "jpeg_quality",
        "post_op_order",
        "post_blur_radius",
        "post_blur_effective",
        "post_sharpen_amount",
        "post_sharpen_radius",
        "post_sharpen_threshold",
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
