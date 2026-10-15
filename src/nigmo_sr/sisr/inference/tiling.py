"""Whole-image and tiled (overlapping, batched) SISR forward passes."""
import torch
import torch.nn.functional as F


def _autocast(device: str, use_amp: bool):
    return torch.autocast(device_type="cuda", enabled=bool(use_amp) and str(device).startswith("cuda"))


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
    img_pad = F.pad(img.unsqueeze(0), (pad, pad, pad, pad), mode="reflect")
    ys = list(range(0, H - tile, tile)) + [H - tile]
    xs = list(range(0, W - tile, tile)) + [W - tile]
    patches = []
    coords = []
    for y in ys:
        for x in xs:
            patch = img_pad[:, :, y : y + tile + 2 * pad, x : x + tile + 2 * pad]
            patches.append(patch)
            coords.append((y, x))

    sr = torch.zeros(C, H * scale, W * scale, device=device, dtype=torch.float32)
    for i in range(0, len(patches), tile_batch):
        batch = torch.cat(patches[i : i + tile_batch], dim=0)
        if channels_last:
            batch = batch.to(memory_format=torch.channels_last)
        batch = batch.to(device, non_blocking=True)
        with _autocast(device, use_amp):
            sr_batch = G(batch)
        sr_batch = sr_batch.float()
        for j, (y, x) in enumerate(coords[i : i + tile_batch]):
            core = sr_batch[j, :, pad * scale : pad * scale + tile * scale, pad * scale : pad * scale + tile * scale]
            dy0, dy1 = y * scale, (y + tile) * scale
            dx0, dx1 = x * scale, (x + tile) * scale
            sr[:, dy0:dy1, dx0:dx1].copy_(core)
    return sr.clamp_(0, 1)
