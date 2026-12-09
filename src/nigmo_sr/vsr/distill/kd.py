"""Utilities for shrinking a trained PropVSRNet into a shallower student.

The fast path is *depth-remapped initialization*: non-trunk weights are copied
exactly, while student residual blocks are sampled across the full teacher
trunk depth instead of simply dropping the teacher's tail blocks.

With ``steps > 0`` this module additionally performs short teacher-only
knowledge distillation on random LR crops from the inference input.  Only the
student trunk is optimized; feature extraction, propagation/fusion and output
layers remain copied/frozen.  The resulting generator-only student checkpoint
is cached so later inference runs do not repeat distillation.
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ...common.checkpoint import extract_generator_state
from ...common.flow import make_base_grid
from ..archs.propvsr import PropVSRNet
from .calibration import CalibrationSampler
from .remap import depth_map, initialize_student_from_teacher


def _center_fused(model: PropVSRNet, lr_stack: Sequence[torch.Tensor]) -> torch.Tensor:
    """Exact center-only propagation used to produce the trunk input."""
    k = len(lr_stack)
    c = k // 2
    feats = [model.feat(x) for x in lr_stack]
    base_grid = make_base_grid(feats[0])

    h = torch.zeros_like(feats[0])
    for t in range(c + 1):
        if t > 0:
            flow = model.flow(lr_stack[t - 1], lr_stack[t])
            h = model._warp_feat(h, flow, base_grid)
        h = model.fuse_fwd(torch.cat([feats[t], h], dim=1))
    h_fwd = h

    h = torch.zeros_like(feats[0])
    for t in range(k - 1, c - 1, -1):
        if t < k - 1:
            flow = model.flow(lr_stack[t + 1], lr_stack[t])
            h = model._warp_feat(h, flow, base_grid)
        h = model.fuse_bwd(torch.cat([feats[t], h], dim=1))
    h_bwd = h

    return model.fuse_center(torch.cat([feats[c], h_fwd, h_bwd], dim=1))


def _run_trunk_with_taps(
    model: PropVSRNet,
    fused: torch.Tensor,
    tap_indices: Sequence[int],
) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
    taps = {}
    h = fused
    tap_set = set(tap_indices)
    for idx, block in enumerate(model.trunk):
        h = block(h)
        if idx in tap_set:
            taps[idx] = h
    out_feat = h + fused
    sr = model.tail(model.ups(out_feat))
    return sr, taps


def _feature_taps(student_blocks: int, teacher_blocks: int, points: int = 8):
    points = max(1, min(points, student_blocks))
    if points == 1:
        s_indices = [student_blocks - 1]
    else:
        s_indices = sorted({
            int(round(i * (student_blocks - 1) / float(points - 1)))
            for i in range(points)
        })
    full_map = depth_map(teacher_blocks, student_blocks)
    t_indices = [full_map[i] for i in s_indices]
    return s_indices, t_indices


def _checkpoint_signature(path: str):
    st = os.stat(path)
    return {
        "source": os.path.abspath(path),
        "source_size": int(st.st_size),
        "source_mtime_ns": int(st.st_mtime_ns),
    }


def default_distill_path(weights: str, student_blocks: int) -> str:
    root, ext = os.path.splitext(weights)
    ext = ext or ".pt"
    return f"{root}.distill{student_blocks}{ext}"


def _cache_matches(meta: dict, source_weights: str, student_blocks: int, scale: int, n_feats: int, T: int,
                   steps: int, crop: int, lr: float, seed: int, feature_points: int,
                   causal_post: bool = False, causal_post_blocks: int = 3,
                   flow_units: str = "normalized") -> bool:
    if not isinstance(meta, dict):
        return False
    sig = _checkpoint_signature(source_weights)
    expected = {
        **sig,
        "student_blocks": int(student_blocks),
        "scale": int(scale),
        "n_feats": int(n_feats),
        "T": int(T),
        "steps": int(steps),
        "crop": int(crop),
        "lr": float(lr),
        "seed": int(seed),
        "feature_points": int(feature_points),
        "causal_post": bool(causal_post),
        "causal_post_blocks": int(causal_post_blocks),
        "flow_units": str(flow_units),
    }
    return all(meta.get(k) == v for k, v in expected.items())


def distill_propvsr(
    teacher_state: Dict[str, torch.Tensor],
    source_weights: str,
    lr_root: str,
    scale: int,
    n_feats: int,
    teacher_blocks: int,
    student_blocks: int,
    T: int,
    device: torch.device,
    steps: int = 100,
    crop: int = 64,
    lr: float = 2e-5,
    out_path: Optional[str] = None,
    rebuild: bool = False,
    seed: int = 1234,
    feature_points: int = 8,
    causal_post: bool = False,
    causal_post_blocks: int = 3,
    flow_units: str = "normalized",
) -> Tuple[PropVSRNet, str, bool]:
    """Return a prepared student, cache path, and whether KD ran this call."""
    if student_blocks >= teacher_blocks:
        raise ValueError("distill_propvsr requires student_blocks < teacher_blocks")

    if out_path is None:
        out_path = default_distill_path(source_weights, student_blocks)
        if causal_post:
            root, ext = os.path.splitext(out_path)
            out_path = f"{root}.causalpost{causal_post_blocks}{ext or '.pt'}"
    if os.path.isfile(out_path) and not rebuild:
        try:
            cached = torch.load(out_path, map_location="cpu")
            if isinstance(cached, dict) and _cache_matches(
                cached.get("distill_meta", {}), source_weights, student_blocks, scale, n_feats, T,
                steps, crop, lr, seed, feature_points, causal_post, causal_post_blocks, flow_units
            ):
                student = PropVSRNet(
                    scale=scale, n_feats=n_feats, n_resblocks=student_blocks, T=T,
                    causal_post=causal_post, causal_post_blocks=causal_post_blocks,
                    flow_units=flow_units,
                )
                student.load_state_dict(extract_generator_state(cached), strict=True)
                print(f"[distill] using cached {student_blocks}-block student: {out_path}")
                return student, out_path, False
        except Exception as exc:
            print(f"[distill] cached student could not be used ({type(exc).__name__}: {exc}); rebuilding")

    student = PropVSRNet(
        scale=scale, n_feats=n_feats, n_resblocks=student_blocks, T=T,
        causal_post=causal_post, causal_post_blocks=causal_post_blocks,
        flow_units=flow_units,
    )
    mapping, incompat = initialize_student_from_teacher(
        student, teacher_state, teacher_blocks, student_blocks
    )
    print(f"[distill] depth-remapped teacher {teacher_blocks} -> student {student_blocks} blocks")
    print(f"[distill] trunk map: {mapping}")
    if incompat.missing_keys:
        print(f"[distill] init missing keys: {len(incompat.missing_keys)}")

    if steps > 0:
        teacher = PropVSRNet(scale=scale, n_feats=n_feats, n_resblocks=teacher_blocks, T=T, flow_units=flow_units)
        inc = teacher.load_state_dict(teacher_state, strict=False)
        if inc.missing_keys:
            print(f"[distill] WARNING: teacher missing {len(inc.missing_keys)} keys")

        teacher.to(device).eval()
        student.to(device).train()
        for p in teacher.parameters():
            p.requires_grad_(False)
        # The copied non-trunk modules are already teacher-identical.  Training
        # only the trunk focuses capacity exactly where depth was removed.
        for name, p in student.named_parameters():
            p.requires_grad_(name.startswith("trunk."))

        optimizer = torch.optim.AdamW(student.trunk.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.0)
        use_amp = device.type == "cuda"
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        except (AttributeError, TypeError):
            # PyTorch 2.1 compatibility.
            scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        sampler = CalibrationSampler(lr_root, T=T, crop=crop, seed=seed)
        s_taps, t_taps = _feature_taps(student_blocks, teacher_blocks, feature_points)
        print(
            f"[distill] KD calibration: steps={steps} crop={crop} lr={lr:g} "
            f"feature_taps={len(s_taps)}"
        )

        try:
            for step in range(1, steps + 1):
                lr_stack = [x.to(device, non_blocking=True) for x in sampler.sample()]
                optimizer.zero_grad(set_to_none=True)

                with torch.no_grad():
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                        # Non-trunk weights are exact copies, so compute the
                        # expensive propagation/fusion once with the teacher and
                        # feed the same detached fused representation to student.
                        fused = _center_fused(teacher, lr_stack)
                        teacher_sr, teacher_tap_dict = _run_trunk_with_taps(teacher, fused, t_taps)

                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    student_sr, student_tap_dict = _run_trunk_with_taps(student, fused.detach(), s_taps)

                    loss_out = F.smooth_l1_loss(student_sr, teacher_sr.detach())
                    feat_losses = [
                        F.smooth_l1_loss(student_tap_dict[s], teacher_tap_dict[t].detach())
                        for s, t in zip(s_taps, t_taps)
                    ]
                    loss_feat = torch.stack(feat_losses).mean() if feat_losses else loss_out.new_zeros(())

                    s_mean = student_sr.mean(dim=(2, 3))
                    t_mean = teacher_sr.mean(dim=(2, 3))
                    s_std = student_sr.float().std(dim=(2, 3), unbiased=False)
                    t_std = teacher_sr.float().std(dim=(2, 3), unbiased=False)
                    loss_stats = F.l1_loss(s_mean.float(), t_mean.float()) + F.l1_loss(s_std, t_std)

                    # Output imitation is dominant. Intermediate features guide
                    # the shallower trunk through the teacher's full depth, and
                    # the small mean/std term specifically helps preserve the
                    # teacher's color/contrast response.
                    loss = loss_out + 0.05 * loss_feat + 0.10 * loss_stats

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                if step == 1 or step == steps or step % max(1, steps // 10) == 0:
                    print(
                        f"[distill] {step:4d}/{steps} "
                        f"loss={loss.item():.6f} out={loss_out.item():.6f} "
                        f"feat={loss_feat.item():.6f} stats={loss_stats.item():.6f}"
                    )
        finally:
            sampler.close()

        student.eval()
        student.cpu()
        del teacher
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Restore requires_grad flags before saving/returning; inference does not
    # care, but this makes the checkpoint a normal reusable generator.
    for p in student.parameters():
        p.requires_grad_(True)

    meta = {
        **_checkpoint_signature(source_weights),
        "teacher_blocks": int(teacher_blocks),
        "student_blocks": int(student_blocks),
        "scale": int(scale),
        "n_feats": int(n_feats),
        "T": int(T),
        "steps": int(steps),
        "crop": int(crop),
        "lr": float(lr),
        "seed": int(seed),
        "feature_points": int(feature_points),
        "causal_post": bool(causal_post),
        "causal_post_blocks": int(causal_post_blocks),
        "flow_units": str(flow_units),
        "depth_map": mapping,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in student.state_dict().items()}
    torch.save({"G": cpu_state, "arch": student.arch_config(), "distill_meta": meta}, out_path)
    print(f"[distill] saved student checkpoint: {out_path}")
    return student, out_path, steps > 0
