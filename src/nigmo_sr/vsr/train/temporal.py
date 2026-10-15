"""Training-sequence generation for the VSR GAN trainer: legacy prev/center/next
triplets, causal-post recurrent unrolls with truncated BPTT, temporal-D inputs,
and the staged freeze policy. Pure functions of (G, frame stacks, args)."""
import torch

from ...common.train_utils import set_requires_grad
from ..archs.propvsr import PropVSRNet


def _legacy_generator_triplet(G, lr_stack):
    """Original independent prev/center/next generation for non-causal models."""
    if len(lr_stack) < 3:
        x = G(lr_stack)
        return [x, x, x]
    prev_window = [lr_stack[0]] + lr_stack[:-1]
    next_window = lr_stack[1:] + [lr_stack[-1]]
    return [G(prev_window), G(lr_stack), G(next_window)]


def _causal_generator_unroll(G, lr_frames, T, unroll, bptt=0):
    """Generate U consecutive center outputs while carrying post-refine state.

    ``bptt`` controls how many final outputs keep autograd history. Earlier
    outputs are recurrent burn-in under no_grad, so a long temporal state can be
    presented to the post-refiner without retaining U complete backbone graphs.
    bptt=0 means full backprop through the entire unroll.

    Returns (all_outputs, active_start), where outputs before active_start are
    burn-in and should not be used for generator losses requiring gradients.
    """
    if not (isinstance(G, PropVSRNet) and getattr(G, 'causal_post', False)):
        raise ValueError('_causal_generator_unroll requires PropVSRNet with causal_post enabled')
    if len(lr_frames) < T + unroll - 1:
        raise ValueError(
            f'Need at least T+unroll-1={T + unroll - 1} LR frames, got {len(lr_frames)}'
        )
    if bptt < 0 or bptt > unroll:
        raise ValueError('bptt must be 0 or in [1, unroll]')

    active_start = 0 if bptt == 0 else unroll - bptt
    grad_enabled = torch.is_grad_enabled()
    r = T // 2
    state = None
    outputs = []

    for i in range(unroll):
        window = lr_frames[i:i + T]
        prev_lr = lr_frames[i + r - 1] if i > 0 else None
        keep_grad = grad_enabled and i >= active_start

        if keep_grad:
            out, state = G(
                window,
                prev_post_feat=state,
                prev_lr=prev_lr,
                return_state=True,
            )
        else:
            with torch.no_grad():
                out, state = G(
                    window,
                    prev_post_feat=state,
                    prev_lr=prev_lr,
                    return_state=True,
                )
            # Explicitly sever any prior history at the burn-in/train boundary.
            state = state.detach()
        outputs.append(out)

    return outputs, active_start


def _training_sequences(G, lr_stack, hr_stack, args):
    """Return generated outputs and paired GT/LR center sequences.

    For causal-post training this uses true consecutive T-frame windows from the
    enlarged dataset sample. Legacy/non-causal training keeps the old triplet
    behavior exactly.
    """
    is_causal = isinstance(G, PropVSRNet) and getattr(G, 'causal_post', False)
    if not is_causal:
        sr_seq = _legacy_generator_triplet(G, lr_stack)
        c = len(hr_stack) // 2
        gt_seq = [hr_stack[c - 1], hr_stack[c], hr_stack[c + 1]]
        lr_centers = [lr_stack[c - 1], lr_stack[c], lr_stack[c + 1]]
        return sr_seq, gt_seq, lr_centers, 0

    U = args.causal_unroll
    r = args.T // 2
    sr_seq, active_start = _causal_generator_unroll(
        G, lr_stack, args.T, U, bptt=args.causal_bptt
    )
    gt_seq = [hr_stack[r + i] for i in range(U)]
    lr_centers = [lr_stack[r + i] for i in range(U)]
    return sr_seq, gt_seq, lr_centers, active_start


def _temporal_disc_batch(seq, mode='rgb'):
    """Build a batched collection of local 3-frame temporal discriminator inputs."""
    if len(seq) < 3:
        raise ValueError('Temporal discriminator requires at least 3 outputs')
    xs = []
    for i in range(1, len(seq) - 1):
        prev, center, nxt = seq[i - 1], seq[i], seq[i + 1]
        if mode == 'rgb':
            x = torch.cat([prev, center, nxt], dim=1)
        elif mode == 'delta':
            # Explicitly devote 2/3 of Dt's channels to temporal change.
            x = torch.cat([center, center - prev, nxt - center], dim=1)
        else:
            raise ValueError(f'Unknown temporal discriminator mode: {mode}')
        xs.append(x)
    return torch.cat(xs, dim=0)


def _set_module_grad(module, flag):
    if module is None:
        return
    for p in module.parameters():
        p.requires_grad_(flag)


def _apply_generator_freeze_policy(G, step, args, run_start_step=0):
    """Apply independently timed freezes while always training post_refine.

    Groups for PropVSR:
      pre-temporal = feat + flow + fuse_fwd/bwd/center
      spatial      = trunk + ups + tail
      post-refine  = post_refine (always trainable when enabled)
    """
    set_requires_grad(G, True)
    if not (isinstance(G, PropVSRNet) and getattr(G, 'causal_post', False)):
        return False, False

    freeze_pre_until = run_start_step + args.freeze_pre_temporal
    freeze_spatial_until = run_start_step + args.freeze_spatial
    freeze_pre = args.freeze_pre_temporal > 0 and step <= freeze_pre_until
    freeze_spatial = args.freeze_spatial > 0 and step <= freeze_spatial_until

    if freeze_pre:
        for m in (G.feat, G.flow, G.fuse_fwd, G.fuse_bwd, G.fuse_center):
            _set_module_grad(m, False)
    if freeze_spatial:
        for m in (G.trunk, G.ups, G.tail):
            _set_module_grad(m, False)

    # This experiment exists to teach the dedicated temporal correction path.
    _set_module_grad(G.post_refine, True)
    return freeze_pre, freeze_spatial
