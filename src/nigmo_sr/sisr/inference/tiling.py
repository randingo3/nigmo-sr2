"""Whole-image and tiled (overlapping, feathered, batched) SISR forward passes."""
import math

import torch
import torch.nn.functional as F


def _autocast(device: str, use_amp: bool):
    return torch.autocast(device_type="cuda", enabled=bool(use_amp) and str(device).startswith("cuda"))


def _feather_window_2d(size: int, ramp_len: int, device: str) -> torch.Tensor:
    """Create a strictly positive [1, size, size] raised-cosine feather window.

    When adjacent tiles overlap by ``ramp_len`` pixels, opposing ramps sum to 1.0.
    """
    w = torch.ones(size, device=device, dtype=torch.float32)
    r = min(ramp_len, size // 2)
    if r > 0:
        t = (torch.arange(r, device=device, dtype=torch.float32) + 0.5) / float(r)
        ramp = 0.5 * (1.0 - torch.cos(math.pi * t))
        w[:r] = ramp
        w[-r:] = ramp.flip(0)
    return (w[:, None] * w[None, :]).unsqueeze(0)


@torch.no_grad()
def forward_whole(G, batch: torch.Tensor, device: str, use_amp: bool, channels_last: bool):
    batch = batch.to(device, non_blocking=True)
    if channels_last:
        batch = batch.to(memory_format=torch.channels_last)
    with _autocast(device, use_amp):
        out = G(batch)
    return out.float().clamp_(0, 1)


@torch.no_grad()
def forward_tiled_batched(
    G,
    img: torch.Tensor,
    device: str,
    scale: int,
    tile: int,
    pad: int,
    tile_batch: int,
    use_amp: bool,
    channels_last: bool,
):
    C, H, W = img.shape
    tile = min(tile, H, W)
    pad = max(0, int(pad))

    # For degradation-conditioned models (BlindSRUNet), compute the global
    # embedding once on the full image so every tile shares identical conditioning.
    global_cond = None
    if hasattr(G, "deg_encoder"):
        full = img.unsqueeze(0).to(device, non_blocking=True)
        if channels_last:
            full = full.to(memory_format=torch.channels_last)
        with _autocast(device, use_amp):
            global_cond = G.deg_encoder(full)

    pad_mode = "replicate" if (pad >= H or pad >= W) else "reflect"
    img_pad = F.pad(img.unsqueeze(0), (pad, pad, pad, pad), mode=pad_mode) if pad > 0 else img.unsqueeze(0)
    ys = list(range(0, H - tile, tile)) + [H - tile]
    xs = list(range(0, W - tile, tile)) + [W - tile]
    patches = []
    coords = []
    for y in ys:
        for x in xs:
            patch = img_pad[:, :, y : y + tile + 2 * pad, x : x + tile + 2 * pad]
            patches.append(patch)
            coords.append((y, x))

    # Keep half of ``pad`` as feathered overlap between adjacent tiles while still
    # discarding the outermost ``drop = pad - blend`` pixels that touch tile borders.
    blend = min(pad // 2, tile // 2)
    drop = pad - blend
    keep_hr = (tile + 2 * blend) * scale
    win = _feather_window_2d(keep_hr, 2 * blend * scale, device=device)

    sr = torch.zeros(C, H * scale, W * scale, device=device, dtype=torch.float32)
    weight = torch.zeros(1, H * scale, W * scale, device=device, dtype=torch.float32)

    H_hr, W_hr = H * scale, W * scale
    drop_hr = drop * scale
    blend_hr = blend * scale

    for i in range(0, len(patches), tile_batch):
        batch = torch.cat(patches[i : i + tile_batch], dim=0)
        if channels_last:
            batch = batch.to(memory_format=torch.channels_last)
        batch = batch.to(device, non_blocking=True)
        with _autocast(device, use_amp):
            if global_cond is not None:
                sr_batch = G(batch, cond=global_cond)
            else:
                sr_batch = G(batch)
        sr_batch = sr_batch.float()
        for j, (y, x) in enumerate(coords[i : i + tile_batch]):
            tile_out = sr_batch[j, :, drop_hr : drop_hr + keep_hr, drop_hr : drop_hr + keep_hr]

            # Destination bounds in HR coordinates (may extend past [0, H_hr/W_hr] by blend_hr).
            oy0 = y * scale - blend_hr
            ox0 = x * scale - blend_hr
            oy1 = oy0 + keep_hr
            ox1 = ox0 + keep_hr

            dy0, dy1 = max(0, oy0), min(H_hr, oy1)
            dx0, dx1 = max(0, ox0), min(W_hr, ox1)
            sy0, sx0 = dy0 - oy0, dx0 - ox0
            sy1, sx1 = sy0 + (dy1 - dy0), sx0 + (dx1 - dx0)

            w_crop = win[:, sy0:sy1, sx0:sx1]
            sr[:, dy0:dy1, dx0:dx1].add_(tile_out[:, sy0:sy1, sx0:sx1] * w_crop)
            weight[:, dy0:dy1, dx0:dx1].add_(w_crop)

    sr.div_(weight.clamp_min_(1e-6))
    return sr.clamp_(0, 1)
