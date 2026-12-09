"""Sampling-grid helpers and the two warp conventions used in the repo.

* ``warp_with_flow``: flow is in *normalized* grid units (PropVSR's LRFlow).
* ``flow_warp``: flow is in *pixels* (SPyNet / BasicVSR++, VSRNet's OffsetAlign,
  the temporal-consistency loss).

They are deliberately separate functions: mixing them up silently produces
wrong (but plausible-looking) warps.
"""
import torch
import torch.nn.functional as F


def make_base_grid(x):
    """Create a [1,H,W,2] float32 normalized sampling grid matching ``x``.

    The batch dimension is intentionally 1 so it broadcasts across the batch.
    Always built in float32 regardless of ``x.dtype`` so FP16/BF16 inference
    and AMP training keep sub-pixel accuracy at HD/4K resolutions.
    Callers that perform repeated warps at one resolution can cache this tensor.
    """
    _, _, H, W = x.shape
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, H, device=x.device, dtype=torch.float32),
        torch.linspace(-1, 1, W, device=x.device, dtype=torch.float32),
        indexing='ij'
    )
    return torch.stack((xx, yy), dim=-1).unsqueeze(0)  # [1,H,W,2]


def warp_with_flow(x, flow, base_grid=None):
    """
    x:         [B,C,H,W]
    flow:      [B,2,H,W] in NORMALIZED grid units (dx, dy)
    base_grid: optional cached [1,H,W,2] (or [B,H,W,2]) normalized grid

    Supplying ``base_grid`` avoids rebuilding linspace/meshgrid/stack for every
    warp. Sampling coordinates and interpolation are computed in float32 when
    ``x`` is lower precision to prevent FP16 border quantization.
    """
    if base_grid is None:
        base_grid = make_base_grid(x)
    else:
        base_grid = base_grid.to(device=x.device, dtype=torch.float32)

    # [B,2,H,W] -> [B,H,W,2]; base_grid broadcasts over batch.
    grid = base_grid + flow.float().permute(0, 2, 3, 1)
    if x.dtype != torch.float32:
        return F.grid_sample(
            x.float(), grid, mode='bilinear', align_corners=True, padding_mode='border'
        ).to(dtype=x.dtype)
    return F.grid_sample(x, grid, mode='bilinear', align_corners=True, padding_mode='border')


def flow_warp(
    x: torch.Tensor,
    flow: torch.Tensor,
    *,
    padding_mode: str = "zeros",
    align_corners: bool = True,
    base_grid: torch.Tensor = None,
) -> torch.Tensor:
    """Warp x using pixel-space flow (float32 grid for sub-pixel accuracy).

    Args:
        x: [N,C,H,W]
        flow: [N,2,H,W], channels are dx, dy in *pixels* from target to source.
        base_grid: optional cached [1,H,W,2] normalized float32 grid.
    """
    _, _, h, w = x.shape
    if flow.shape[-2:] != (h, w):
        raise ValueError(f"flow spatial size {flow.shape[-2:]} != feature size {(h, w)}")

    if base_grid is None:
        base_grid = make_base_grid(x)
    else:
        base_grid = base_grid.to(device=x.device, dtype=torch.float32)

    flow_f = flow.float()
    if w > 1:
        grid_x = base_grid[..., 0] + flow_f[:, 0] * (2.0 / (w - 1))
    else:
        grid_x = torch.zeros_like(flow_f[:, 0])
    if h > 1:
        grid_y = base_grid[..., 1] + flow_f[:, 1] * (2.0 / (h - 1))
    else:
        grid_y = torch.zeros_like(flow_f[:, 1])
    grid_norm = torch.stack((grid_x, grid_y), dim=-1)

    if x.dtype != torch.float32:
        return F.grid_sample(
            x.float(),
            grid_norm,
            mode="bilinear",
            padding_mode=padding_mode,
            align_corners=align_corners,
        ).to(dtype=x.dtype)
    return F.grid_sample(
        x,
        grid_norm,
        mode="bilinear",
        padding_mode=padding_mode,
        align_corners=align_corners,
    )
