"""Streaming sliding-window inference for VSRNet / PropVSRNet.

Per-frame features (and, for PropVSR, adjacent-frame flows and the sampling
grid) are cached across overlapping windows, so each new frame costs one
feature extraction + two flow estimates instead of a full T-frame forward.
"""
from collections import deque
from typing import List

import torch

from ...common.flow import make_base_grid
from ...common.runtime import autocast_ctx as _autocast_ctx
from ..archs.propvsr import PropVSRNet


@torch.inference_mode()
def stream_sequence_SR_fast(model, frames_cpu: List[torch.Tensor], device, T: int, precision: str,
                            initial_post_state=None, initial_prev_lr_cpu=None,
                            return_post_state: bool = False):
    """
    Fast sliding-window inference with feature/flow/grid caching.

    When ``model.causal_post`` is enabled, the refined post-trunk feature is
    carried frame-to-frame.  ``initial_post_state`` and ``initial_prev_lr_cpu``
    allow that state to continue cleanly across ``--max_seq_len`` video chunks.
    """
    if len(frames_cpu) == 0:
        return ([], initial_post_state) if return_post_state else []
    if T % 2 != 1:
        raise ValueError("T must be odd")
    r = T // 2

    left = [frames_cpu[0] for _ in range(r)]
    right = [frames_cpu[-1] for _ in range(r)]
    seq = left + frames_cpu + right

    out_list: List[torch.Tensor] = []
    gpu_frames: deque = deque(maxlen=T)
    feats: deque = deque(maxlen=T)

    for i in range(T):
        x = seq[i].to(device, non_blocking=True).to(memory_format=torch.channels_last)
        gpu_frames.append(x)

    is_prop = isinstance(model, PropVSRNet)
    is_causal_post = is_prop and getattr(model, "causal_post", False)
    fwd_flows: deque = deque(maxlen=max(T - 1, 1))
    bwd_flows: deque = deque(maxlen=max(T - 1, 1))
    base_grid = None
    post_state = initial_post_state
    external_prev_lr_gpu = None

    if is_causal_post and post_state is not None and initial_prev_lr_cpu is not None:
        external_prev_lr_gpu = initial_prev_lr_cpu.to(device, non_blocking=True).to(memory_format=torch.channels_last)

    with _autocast_ctx(device, precision):
        for x in list(gpu_frames):
            feats.append(model.feat(x))

        if is_prop:
            base_grid = make_base_grid(feats[0])
            gf = list(gpu_frames)
            for i in range(T - 1):
                fwd_flows.append(model.flow(gf[i], gf[i + 1]))
                bwd_flows.append(model.flow(gf[i + 1], gf[i]))

    for t in range(len(frames_cpu)):
        gf_list = list(gpu_frames)
        center_lr = gf_list[r]
        with _autocast_ctx(device, precision):
            if is_prop:
                post_flow = None
                prev_lr_for_post = None
                if is_causal_post and post_state is not None:
                    if t == 0 and external_prev_lr_gpu is not None:
                        prev_lr_for_post = external_prev_lr_gpu
                        post_flow = model.flow(external_prev_lr_gpu, center_lr)
                    else:
                        # Pair (c-1 -> c) is previous output center -> current center.
                        prev_lr_for_post = gf_list[r - 1]
                        post_flow = list(fwd_flows)[r - 1]

                sr, new_post_state = model.forward_from_cached(
                    list(feats), list(fwd_flows), list(bwd_flows), base_grid,
                    prev_post_feat=post_state, post_flow=post_flow,
                    prev_lr=prev_lr_for_post, center_lr=center_lr,
                )
                if is_causal_post:
                    post_state = new_post_state
            else:
                sr = model.forward_from_feats(list(feats), center_lr=center_lr)

        out_list.append(sr.detach().cpu())

        if t < len(frames_cpu) - 1:
            nxt = seq[t + T].to(device, non_blocking=True).to(memory_format=torch.channels_last)
            old_last = gpu_frames[-1]
            with _autocast_ctx(device, precision):
                nxt_feat = model.feat(nxt)
                if is_prop:
                    fwd_new = model.flow(old_last, nxt)
                    bwd_new = model.flow(nxt, old_last)

            gpu_frames.append(nxt)
            feats.append(nxt_feat)
            if is_prop:
                fwd_flows.append(fwd_new)
                bwd_flows.append(bwd_new)

    return (out_list, post_state) if return_post_state else out_list
