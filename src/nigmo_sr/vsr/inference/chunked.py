"""Whole-clip BasicVSR++ inference in overlapping temporal chunks."""
from typing import List

import torch

from ...common.runtime import autocast_ctx


@torch.inference_mode()
def infer_sequence_chunked(
    model,
    frames_cpu: List[torch.Tensor],
    device,
    *,
    precision: str,
    chunk: int,
    overlap: int,
) -> List[torch.Tensor]:
    n = len(frames_cpu)
    if n < 3:
        raise ValueError("Need at least 3 frames for BasicVSR++ inference")

    def run_window(a: int, b: int) -> torch.Tensor:
        x = torch.stack(frames_cpu[a:b], dim=0).unsqueeze(0).to(device, non_blocking=True)
        with autocast_ctx(device, precision):
            y = model(x).clamp(0, 1)
        return y[0].float().cpu()

    if chunk <= 0 or n <= chunk:
        y = run_window(0, n)
        return [y[i] for i in range(n)]

    if overlap < 0:
        raise ValueError("overlap must be >=0")
    if chunk <= 2 * overlap + 2:
        raise ValueError("chunk must be > 2*overlap+2")

    core = chunk - 2 * overlap
    outputs: List[torch.Tensor | None] = [None] * n
    core_start = 0
    while core_start < n:
        core_end = min(n, core_start + core)
        win_start = max(0, core_start - overlap)
        win_end = min(n, core_end + overlap)
        # Maintain >=3 frames at very short final edge.
        if win_end - win_start < 3:
            win_start = max(0, win_end - 3)
        print(f"[chunk] window {win_start}:{win_end} | keep {core_start}:{core_end}")
        y = run_window(win_start, win_end)
        for g in range(core_start, core_end):
            outputs[g] = y[g - win_start]
        core_start = core_end

    if any(x is None for x in outputs):
        raise RuntimeError("chunk assembly left missing output frames")
    return [x for x in outputs if x is not None]
