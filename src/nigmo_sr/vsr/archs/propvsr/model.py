"""Bidirectional propagation VSR (``--temporal_mode propagation``)."""
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from ....common.blocks import ResBlock, Upsampler, default_conv
from ....common.flow import flow_warp, make_base_grid, warp_with_flow
from .lr_flow import LRFlow, PyramidLRFlow
from .refiner import CausalPostTrunkRefiner


class PropVSRNet(nn.Module):
    """
    Bidirectional feature propagation over the LR window, output center frame SR.

    Optional ``causal_post`` adds a lightweight recurrent temporal refiner after
    the large reconstruction trunk (and after ``ups``), immediately before the
    RGB tail.  The recurrent state is the previous refined reconstruction
    feature.  It is motion-warped into the current frame with LRFlow, then used
    to gate a residual correction.  This leaves the original architecture
    untouched when ``causal_post=False``.
    """
    def __init__(self, scale=2, n_feats=64, n_resblocks=40, T=5, prop_blocks=2,
                 causal_post=False, causal_post_blocks=3, flow_units="pixels",
                 flow_type="simple", global_residual=False, causal_occlusion=False,
                 scene_cut_thresh=None):
        super().__init__()
        assert T % 2 == 1
        if flow_units not in ("pixels", "normalized"):
            raise ValueError(f"flow_units must be 'pixels' or 'normalized', got {flow_units!r}")
        if flow_type not in ("simple", "pyramid"):
            raise ValueError(f"flow_type must be 'simple' or 'pyramid', got {flow_type!r}")
        if flow_type == "pyramid" and flow_units != "pixels":
            flow_units = "pixels"
        self.scale = scale
        self.T = T
        self.causal_post = bool(causal_post)
        self.causal_post_blocks = int(causal_post_blocks)
        self.flow_units = str(flow_units)
        self.flow_type = str(flow_type)
        self.global_residual = bool(global_residual)
        self.causal_occlusion = bool(causal_occlusion)
        if scene_cut_thresh is None:
            self.scene_cut_thresh = 0.35 if self.causal_occlusion else 0.0
        else:
            self.scene_cut_thresh = float(scene_cut_thresh)
        self._arch = dict(
            name="propvsr", scale=scale, n_feats=n_feats, n_resblocks=n_resblocks, T=T,
            prop_blocks=prop_blocks, causal_post=self.causal_post,
            causal_post_blocks=self.causal_post_blocks, flow_units=self.flow_units,
            flow_type=self.flow_type, global_residual=self.global_residual,
            causal_occlusion=self.causal_occlusion,
        )

        # keep these names to allow partial checkpoint reuse
        self.feat = nn.Sequential(default_conv(3, n_feats, 3), *[ResBlock(n_feats) for _ in range(8)])
        self.trunk = nn.Sequential(*[ResBlock(n_feats) for _ in range(n_resblocks)])
        self.ups = Upsampler(scale, n_feats, act=True)
        self.tail = default_conv(n_feats, 3, 3)

        # propagation-specific bits
        if self.flow_type == "pyramid":
            self.flow = PyramidLRFlow(ch=3)
        else:
            self.flow = LRFlow(ch=3, flow_units=self.flow_units)

        def make_fuser(in_ch):
            layers = [default_conv(in_ch, n_feats, 3), nn.ReLU(inplace=True)]
            for _ in range(prop_blocks):
                layers.append(ResBlock(n_feats))
            return nn.Sequential(*layers)

        self.fuse_fwd = make_fuser(n_feats * 2)   # [feat_t, warped_h]
        self.fuse_bwd = make_fuser(n_feats * 2)
        self.fuse_center = make_fuser(n_feats * 3)  # [feat_c, h_fwd_c, h_bwd_c]

        self.post_refine = (
            CausalPostTrunkRefiner(
                n_feats=n_feats,
                n_blocks=self.causal_post_blocks,
                occlusion_aware=self.causal_occlusion,
            )
            if self.causal_post else None
        )

    def arch_config(self):
        return dict(self._arch)

    def _flow_to_feature_size(self, flow, feat):
        """Resize flow spatially to match ``feat`` (scaling pixel magnitudes when in pixel units)."""
        if flow.shape[-2:] == feat.shape[-2:]:
            return flow
        h_in, w_in = flow.shape[-2:]
        h_out, w_out = feat.shape[-2:]
        if self.flow_units == "pixels":
            flow_hr = F.interpolate(flow, size=(h_out, w_out), mode='bilinear', align_corners=False)
            sx = float(w_out) / float(w_in)
            sy = float(h_out) / float(h_in)
            return torch.stack((flow_hr[:, 0] * sx, flow_hr[:, 1] * sy), dim=1)
        return F.interpolate(flow, size=(h_out, w_out), mode='bilinear', align_corners=True)

    def _warp_feat(self, feat, flow, base_grid=None):
        """Warp ``feat`` with ``flow`` respecting ``self.flow_units``."""
        if self.flow_units == "pixels":
            return flow_warp(feat, flow, padding_mode='border', align_corners=True, base_grid=base_grid)
        return warp_with_flow(feat, flow, base_grid)

    def _add_global_residual(self, out, center_lr):
        if not self.global_residual or center_lr is None:
            return out
        if self.scale == 1:
            base = center_lr
        else:
            base = F.interpolate(center_lr, size=out.shape[-2:], mode='bicubic', align_corners=False)
        return out + base.to(dtype=out.dtype)

    def _compute_warp_confidence(self, prev_lr, curr_lr, flow_prev_to_cur, out_size):
        """Soft warp confidence in [0, 1] with optional hard scene-cut reset."""
        if prev_lr is None or curr_lr is None:
            return None
        if not self.causal_occlusion and self.scene_cut_thresh <= 0.0:
            return None
        prev_w = self._warp_feat(prev_lr, flow_prev_to_cur)
        rgb_err = (prev_w - curr_lr).abs().mean(dim=1, keepdim=True)
        conf_lr = torch.exp(-10.0 * rgb_err).detach() if self.causal_occlusion else torch.ones_like(rgb_err)
        if self.scene_cut_thresh > 0.0:
            cut = rgb_err.mean(dim=(1, 2, 3), keepdim=True) > self.scene_cut_thresh
            conf_lr = conf_lr.masked_fill(cut, 0.0)
        if conf_lr.shape[-2:] != out_size:
            return F.interpolate(conf_lr, size=out_size, mode='bilinear', align_corners=False)
        return conf_lr

    def apply_causal_post(self, current_feat, prev_post_feat=None, flow_prev_to_cur=None,
                          base_grid=None, prev_lr=None, curr_lr=None):
        """Apply one causal post-trunk recurrence step.

        Returns ``(refined_feature, gate)``.  With no previous state, or when the
        architecture is disabled, this is an exact identity and ``gate`` is None.
        """
        if not self.causal_post or self.post_refine is None or prev_post_feat is None:
            return current_feat, None
        if flow_prev_to_cur is None:
            raise ValueError("flow_prev_to_cur is required when prev_post_feat is supplied")
        if prev_post_feat.shape[:2] != current_feat.shape[:2]:
            raise ValueError(
                f"causal post state shape mismatch: previous={tuple(prev_post_feat.shape)} "
                f"current={tuple(current_feat.shape)}"
            )
        if prev_post_feat.shape[-2:] != current_feat.shape[-2:]:
            raise ValueError(
                f"causal post state spatial mismatch: previous={tuple(prev_post_feat.shape[-2:])} "
                f"current={tuple(current_feat.shape[-2:])}"
            )

        flow_hr = self._flow_to_feature_size(flow_prev_to_cur, current_feat)
        if base_grid is None or base_grid.shape[1:3] != current_feat.shape[-2:]:
            base_grid = make_base_grid(current_feat)
        prev_warped = self._warp_feat(prev_post_feat, flow_hr, base_grid)
        conf_hr = self._compute_warp_confidence(prev_lr, curr_lr, flow_prev_to_cur, current_feat.shape[-2:])
        return self.post_refine(current_feat, prev_warped, confidence=conf_hr)

    def forward(self, lr_stack: list, return_aux: bool = False,
                prev_post_feat=None, prev_lr=None, return_state: bool = False):
        K = len(lr_stack)
        assert K % 2 == 1
        c = K // 2

        B = lr_stack[0].size(0)
        feats = list(self.feat(torch.cat(lr_stack, dim=0)).split(B, dim=0))

        aux = {}
        # Reuse one sampling grid for every warp in this fixed-size window.
        base_grid = make_base_grid(feats[0])

        # forward propagation: 0 -> ... -> center only (frames past center are unused)
        h = torch.zeros_like(feats[0])
        fwd_flows = [None] * K
        for t in range(c + 1):
            if t > 0:
                f = self.flow(lr_stack[t - 1], lr_stack[t])
                fwd_flows[t] = f
                h = self._warp_feat(h, f, base_grid)
            h = self.fuse_fwd(torch.cat([feats[t], h], dim=1))
        h_fwd_c = h

        # backward propagation: K-1 -> ... -> center only
        h = torch.zeros_like(feats[0])
        bwd_flows = [None] * K
        for t in range(K - 1, c - 1, -1):
            if t < K - 1:
                f = self.flow(lr_stack[t + 1], lr_stack[t])
                bwd_flows[t] = f
                h = self._warp_feat(h, f, base_grid)
            h = self.fuse_bwd(torch.cat([feats[t], h], dim=1))
        h_bwd_c = h

        fused = self.fuse_center(torch.cat([feats[c], h_fwd_c, h_bwd_c], dim=1))

        out_feat = self.trunk(fused) + fused
        recon_feat = self.ups(out_feat)

        post_gate = None
        refined_feat = recon_feat
        if self.causal_post and prev_post_feat is not None:
            if prev_lr is None:
                if c <= 0:
                    raise ValueError("prev_lr must be supplied for causal_post when no previous frame exists in the window")
                prev_lr = lr_stack[c - 1]

            # The normal sliding/training path already estimated exactly this
            # previous-center -> current-center flow during forward propagation.
            # Reuse it rather than invoking LRFlow a second time.
            if c > 0 and prev_lr is lr_stack[c - 1] and fwd_flows[c] is not None:
                post_flow = fwd_flows[c]
            else:
                post_flow = self.flow(prev_lr, lr_stack[c])
            refined_feat, post_gate = self.apply_causal_post(
                recon_feat, prev_post_feat=prev_post_feat, flow_prev_to_cur=post_flow,
                prev_lr=prev_lr, curr_lr=lr_stack[c],
            )

        out = self._add_global_residual(self.tail(refined_feat), lr_stack[c])

        if return_aux:
            aux["fwd_flows"] = fwd_flows
            aux["bwd_flows"] = bwd_flows
            if self.causal_post:
                aux["post_gate"] = post_gate

        if return_aux and return_state:
            return out, aux, refined_feat
        if return_aux:
            return out, aux
        if return_state:
            return out, refined_feat
        return out

    def forward_from_cached(self, feats: List[torch.Tensor], fwd_flows: List[torch.Tensor],
                            bwd_flows: List[torch.Tensor], base_grid: torch.Tensor,
                            prev_post_feat=None, post_flow=None,
                            prev_lr=None, center_lr=None):
        """Center reconstruction from cached features/flows/grid (streaming inference).

        ``fwd_flows[i]`` / ``bwd_flows[i]`` are the flows between window frames
        ``i`` and ``i+1``. Returns ``(sr, post_state)``; ``post_state`` is the
        refined reconstruction feature for the causal recurrence, else None.
        """
        K = len(feats)
        c = K // 2
        if len(fwd_flows) != K - 1 or len(bwd_flows) != K - 1:
            raise ValueError("flow cache must contain K-1 adjacent flow pairs")

        # Forward propagation: 0 -> ... -> center only.
        h = torch.zeros_like(feats[0])
        for t in range(c + 1):
            if t > 0:
                h = self._warp_feat(h, fwd_flows[t - 1], base_grid)
            h = self.fuse_fwd(torch.cat([feats[t], h], dim=1))
        h_fwd_c = h

        # Backward propagation: K-1 -> ... -> center only.
        h = torch.zeros_like(feats[0])
        for t in range(K - 1, c - 1, -1):
            if t < K - 1:
                h = self._warp_feat(h, bwd_flows[t], base_grid)
            h = self.fuse_bwd(torch.cat([feats[t], h], dim=1))
        h_bwd_c = h

        fused = self.fuse_center(torch.cat([feats[c], h_fwd_c, h_bwd_c], dim=1))
        out_feat = self.trunk(fused) + fused
        recon_feat = self.ups(out_feat)

        post_state = None
        if self.causal_post:
            refined_feat, _ = self.apply_causal_post(
                recon_feat, prev_post_feat=prev_post_feat, flow_prev_to_cur=post_flow,
                prev_lr=prev_lr, curr_lr=center_lr,
            )
            post_state = refined_feat
        else:
            refined_feat = recon_feat
        out = self._add_global_residual(self.tail(refined_feat), center_lr)
        return out, post_state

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
        post_state = None
        for t in range(K):
            window = [lr_seq[mirror(t+dt)] for dt in range(-r, r+1)]
            if self.causal_post:
                prev_lr = lr_seq[t - 1] if t > 0 else None
                out, post_state = self.forward(
                    window,
                    prev_post_feat=post_state,
                    prev_lr=prev_lr,
                    return_state=True,
                )
            else:
                out = self.forward(window)
            outputs.append(out.clamp(0, 1))
        return outputs
