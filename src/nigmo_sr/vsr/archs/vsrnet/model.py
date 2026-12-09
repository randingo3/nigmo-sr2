"""Sliding-window VSR (``--temporal_mode offset_attn | stack_only``)."""
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from ....common.blocks import ResBlock, Upsampler, default_conv
from .align import OffsetAlign, PyramidOffsetAlign
from .fusion import TemporalAttention


class VSRNet(nn.Module):
    def __init__(self, scale=2, n_feats=64, n_resblocks=40, align_feats=64, temporal_mode='offset_attn',
                 T=5, lr_train_crop=64, align_type='simple', global_residual=False):
        super().__init__()
        assert T % 2 == 1
        if align_type not in ('simple', 'pyramid'):
            raise ValueError(f"align_type must be 'simple' or 'pyramid', got {align_type!r}")
        # ``align_feats`` and ``lr_train_crop`` are retained for CLI/checkpoint
        # config compatibility; OffsetAlign uses ``n_feats`` and pixel offsets.
        self.scale = scale; self.T = T; self.temporal_mode = temporal_mode
        self.align_type = str(align_type)
        self.global_residual = bool(global_residual)
        self._arch = dict(name="vsrnet", scale=scale, n_feats=n_feats, n_resblocks=n_resblocks,
                          align_feats=align_feats, temporal_mode=temporal_mode, T=T,
                          lr_train_crop=lr_train_crop, align_type=self.align_type,
                          global_residual=self.global_residual)
        self.feat = nn.Sequential(default_conv(3, n_feats, 3), *[ResBlock(n_feats) for _ in range(8)])
        if temporal_mode == 'offset_attn':
            if self.align_type == 'pyramid':
                self.align = PyramidOffsetAlign(n_feats=n_feats, lr_train_crop=lr_train_crop)
            else:
                self.align = OffsetAlign(n_feats=n_feats, lr_train_crop=lr_train_crop)
            self.fuse = TemporalAttention(n_feats=n_feats)
        else:
            # stack_only: fuse the concatenated window with a learned 1x1 conv.
            # (Previously this conv was created inside forward(), i.e. fresh random
            # weights on every call that were never trained or saved.)
            self.align = None; self.fuse = None
            self.reduce = nn.Conv2d(n_feats * T, n_feats, 1)
        self.trunk = nn.Sequential(*[ResBlock(n_feats) for _ in range(n_resblocks)])
        self.ups = Upsampler(scale, n_feats, act=True)
        self.tail = default_conv(n_feats, 3, 3)

    def forward(self, lr_stack: list, return_aux: bool=False):
        K = len(lr_stack); assert K % 2 == 1
        c = K // 2
        B = lr_stack[0].size(0)
        feats = list(self.feat(torch.cat(lr_stack, dim=0)).split(B, dim=0))
        ref = feats[c]
        aux = {}
        if self.temporal_mode == 'offset_attn':
            aligned, flows = [], []
            for i, f in enumerate(feats):
                if i == c:
                    aligned.append(f); flows.append(torch.zeros(f.size(0),2,f.size(2),f.size(3), device=f.device))
                else:
                    w, fl = self.align(f, ref)
                    aligned.append(w); flows.append(fl)
            fused, weights = self.fuse(aligned, ref)
            aux['flows'] = flows; aux['weights'] = weights
        else:
            fused = self.reduce(torch.cat(feats, dim=1))
        h = self.trunk(fused) + fused
        out = self.tail(self.ups(h))
        if self.global_residual:
            base = lr_stack[c] if self.scale == 1 else F.interpolate(
                lr_stack[c], size=out.shape[-2:], mode='bicubic', align_corners=False
            )
            out = out + base.to(dtype=out.dtype)
        return (out, aux) if return_aux else out

    def arch_config(self):
        return dict(self._arch)

    def forward_from_feats(self, feats: List[torch.Tensor], center_lr=None) -> torch.Tensor:
        """Center-frame SR from already-extracted ``self.feat`` features.

        Used by streaming inference, which caches per-frame features across
        overlapping windows instead of recomputing them.
        """
        K = len(feats)
        c = K // 2
        ref = feats[c]
        if self.temporal_mode == "offset_attn":
            aligned = []
            for i, f in enumerate(feats):
                if i == c:
                    aligned.append(f)
                else:
                    w, _ = self.align(f, ref)
                    aligned.append(w)
            fused, _ = self.fuse(aligned, ref)
        else:
            fused = self.reduce(torch.cat(feats, dim=1))
        h = self.trunk(fused) + fused
        out = self.tail(self.ups(h))
        if self.global_residual and center_lr is not None:
            base = center_lr if self.scale == 1 else F.interpolate(
                center_lr, size=out.shape[-2:], mode='bicubic', align_corners=False
            )
            out = out + base.to(dtype=out.dtype)
        return out

    @torch.no_grad()
    def infer_sequence(self, lr_seq: List[torch.Tensor], T=5):
        K = len(lr_seq); r = T // 2
        def mirror(i):
            if K == 1:
                return 0
            while i < 0 or i >= K:
                if i < 0:
                    i = -i
                if i >= K:
                    i = 2 * K - i - 2
            return i
        outputs = []
        for t in range(K):
            window = [lr_seq[mirror(t+dt)] for dt in range(-r, r+1)]
            out = self.forward(window)
            outputs.append(out.clamp(0,1))
        return outputs
