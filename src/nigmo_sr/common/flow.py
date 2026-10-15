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
    """Create a [1,H,W,2] normalized sampling grid matching ``x``.

    The batch dimension is intentionally 1 so it broadcasts across the batch.
    Callers that perform repeated warps at one resolution can cache this tensor.
    """
    _, _, H, W = x.shape
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, H, device=x.device, dtype=x.dtype),
        torch.linspace(-1, 1, W, device=x.device, dtype=x.dtype),
        indexing='ij'
    )
    return torch.stack((xx, yy), dim=-1).unsqueeze(0)  # [1,H,W,2]


def warp_with_flow(x, flow, base_grid=None):
    """
    x:         [B,C,H,W]
    flow:      [B,2,H,W] in NORMALIZED grid units (dx, dy)
    base_grid: optional cached [1,H,W,2] (or [B,H,W,2]) normalized grid

    Supplying ``base_grid`` avoids rebuilding linspace/meshgrid/stack for every
    warp.  Omitting it preserves the original standalone behavior.
    """
    if base_grid is None:
        base_grid = make_base_grid(x)

    # [B,2,H,W] -> [B,H,W,2]; base_grid broadcasts over batch.
    grid = base_grid + flow.permute(0, 2, 3, 1)
    return F.grid_sample(x, grid, mode='bilinear', align_corners=True, padding_mode='border')



def flow_warp(
    x: torch.Tensor,
    flow: torch.Tensor,
    *,
    padding_mode: str = "zeros",
    align_corners: bool = True,
) -> torch.Tensor:
    """Warp x using pixel-space flow.

    Args:
        x: [N,C,H,W]
        flow: [N,2,H,W], channels are dx, dy in *pixels* from target to source.
    """
    n, _, h, w = x.shape
    if flow.shape[-2:] != (h, w):
        raise ValueError(f"flow spatial size {flow.shape[-2:]} != feature size {(h, w)}")

    yy, xx = torch.meshgrid(
        torch.arange(h, device=x.device, dtype=x.dtype),
        torch.arange(w, device=x.device, dtype=x.dtype),
        indexing="ij",
    )
    base = torch.stack((xx, yy), dim=-1).unsqueeze(0)  # [1,H,W,2]
    grid = base + flow.permute(0, 2, 3, 1)

    if w > 1:
        grid_x = 2.0 * grid[..., 0] / (w - 1) - 1.0
    else:
        grid_x = torch.zeros_like(grid[..., 0])
    if h > 1:
        grid_y = 2.0 * grid[..., 1] / (h - 1) - 1.0
    else:
        grid_y = torch.zeros_like(grid[..., 1])
    grid_norm = torch.stack((grid_x, grid_y), dim=-1)

    return F.grid_sample(
        x,
        grid_norm,
        mode="bilinear",
        padding_mode=padding_mode,
        align_corners=align_corners,
    )
