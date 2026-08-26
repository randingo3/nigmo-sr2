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
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from vsr_model import PropVSRNet


VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
_TRUNK_RE = re.compile(r"^trunk\.(\d+)\.")


def make_base_grid(x: torch.Tensor) -> torch.Tensor:
    """Local cached-grid helper so distill.py works with older vsr_model.py files too."""
    B, C, H, W = x.shape
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, H, device=x.device, dtype=x.dtype),
        torch.linspace(-1, 1, W, device=x.device, dtype=x.dtype),
        indexing="ij",
    )
    return torch.stack((xx, yy), dim=-1).unsqueeze(0)


def warp_with_flow(x: torch.Tensor, flow: torch.Tensor, base_grid: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Local normalized-flow warp used only by optional KD calibration helpers."""
    if base_grid is None:
        base_grid = make_base_grid(x)
    grid = base_grid + flow.permute(0, 2, 3, 1)
    return F.grid_sample(x, grid, mode="bilinear", align_corners=True, padding_mode="border")


def extract_generator_state(obj) -> Dict[str, torch.Tensor]:
    """Extract and normalize a generator state dict from G-only or full checkpoints."""
    state = None
    if isinstance(obj, dict):
        for key in ("model", "G", "generator", "state_dict"):
            value = obj.get(key)
            if isinstance(value, dict):
                state = value
                break
        if state is None and obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
            state = obj
    if state is None:
        raise ValueError("Could not find generator weights in checkpoint")

    out = {}
    for key, value in state.items():
        if not isinstance(value, torch.Tensor):
            continue
        if key.startswith("module."):
            key = key[7:]
        out[key] = value
    return out


def load_generator_state(path: str) -> Tuple[Dict[str, torch.Tensor], object]:
    obj = torch.load(path, map_location="cpu")
    return extract_generator_state(obj), obj


def infer_trunk_depth(state: Dict[str, torch.Tensor]) -> int:
    indices = []
    for key in state:
        m = _TRUNK_RE.match(key)
        if m:
            indices.append(int(m.group(1)))
    return max(indices) + 1 if indices else 0


def depth_map(teacher_blocks: int, student_blocks: int) -> List[int]:
    """Map student block indices across the teacher's complete depth."""
    if teacher_blocks <= 0 or student_blocks <= 0:
        raise ValueError("teacher_blocks and student_blocks must be positive")
    if student_blocks == 1:
        return [teacher_blocks - 1]
    return [
        int(round(i * (teacher_blocks - 1) / float(student_blocks - 1)))
        for i in range(student_blocks)
    ]


def initialize_student_from_teacher(
    student: torch.nn.Module,
    teacher_state: Dict[str, torch.Tensor],
    teacher_blocks: int,
    student_blocks: int,
) -> Tuple[List[int], torch.nn.modules.module._IncompatibleKeys]:
    """Copy common weights and remap the student trunk over full teacher depth."""
    target = student.state_dict()
    mapped: Dict[str, torch.Tensor] = {}

    # Everything outside the trunk has the same architecture and should be
    # copied exactly.  This preserves flow/fusion, feature extraction, color
    # response in the tail, etc.
    for key, value in teacher_state.items():
        if key.startswith("trunk."):
            continue
        if key in target and target[key].shape == value.shape:
            mapped[key] = value

    mapping = depth_map(teacher_blocks, student_blocks)
    for s_idx, t_idx in enumerate(mapping):
        src_prefix = f"trunk.{t_idx}."
        dst_prefix = f"trunk.{s_idx}."
        for key, value in teacher_state.items():
            if not key.startswith(src_prefix):
                continue
            dst = dst_prefix + key[len(src_prefix):]
            if dst in target and target[dst].shape == value.shape:
                mapped[dst] = value

    incompat = student.load_state_dict(mapped, strict=False)
    return mapping, incompat


def _model_family_from_keys(keys) -> str:
    keys = tuple(keys)
    if any(k.startswith("flow.") for k in keys) or any(k.startswith("fuse_fwd.") for k in keys):
        return "propagation"
    if any(k.startswith("align.") for k in keys) or any(k.startswith("fuse.") for k in keys):
        return "offset_attn"
    # stack_only VSR checkpoints have feat/trunk/ups/tail but no alignment modules.
    if any(k.startswith("feat.") for k in keys) and any(k.startswith("trunk.") for k in keys):
        return "vsr"
    return "unknown"


def _check_depth_remap_compatibility(
    student: torch.nn.Module,
    teacher_state: Dict[str, torch.Tensor],
) -> None:
    """Fail loudly when a depth-only remap would silently copy very little.

    Smart depth remapping assumes the teacher/student have the same feature width
    and the same VSR family.  Shrinking n_feats changes convolution tensor shapes
    and needs learned projections / real KD rather than weight remapping.
    """
    target = student.state_dict()
    teacher_family = _model_family_from_keys(teacher_state.keys())
    student_family = _model_family_from_keys(target.keys())
    if teacher_family != student_family:
        raise ValueError(
            f"Depth remap requires the same generator family; teacher={teacher_family}, "
            f"student={student_family}."
        )

    probe_keys = (
        "feat.0.weight",
        "trunk.0.body.0.weight",
        "tail.weight",
    )
    mismatched = []
    for key in probe_keys:
        if key in teacher_state and key in target and teacher_state[key].shape != target[key].shape:
            mismatched.append((key, tuple(teacher_state[key].shape), tuple(target[key].shape)))
    if mismatched:
        details = "; ".join(f"{k}: teacher{a} vs student{b}" for k, a, b in mismatched)
        raise ValueError(
            "Depth remap only supports depth shrinking with compatible tensor widths. "
            "It looks like n_feats/scale/architecture also changed: " + details
        )


def smart_depth_remap_pretrained(
    student: torch.nn.Module,
    checkpoint_path: str,
) -> dict:
    """Initialize a shallower training model from a deeper VSR checkpoint.

    This performs *initialization only* -- there is no KD/calibration loop.
    All compatible non-trunk tensors are copied exactly. Student residual blocks
    are sampled uniformly across the teacher's complete trunk depth.

    Returns a small metadata dictionary. ``applied`` is False when the source is
    not deeper than the requested student, allowing the caller to fall back to
    its normal pretrained loader.
    """
    teacher_state, _ = load_generator_state(checkpoint_path)
    teacher_blocks = infer_trunk_depth(teacher_state)
    student_blocks = infer_trunk_depth(student.state_dict())

    if teacher_blocks <= 0 or student_blocks <= 0:
        return {
            "applied": False,
            "reason": "could not detect trunk depth",
            "teacher_blocks": teacher_blocks,
            "student_blocks": student_blocks,
        }
    if teacher_blocks <= student_blocks:
        return {
            "applied": False,
            "reason": "pretrained generator is not deeper than the requested model",
            "teacher_blocks": teacher_blocks,
            "student_blocks": student_blocks,
        }

    _check_depth_remap_compatibility(student, teacher_state)
    mapping, incompat = initialize_student_from_teacher(
        student, teacher_state, teacher_blocks, student_blocks
    )

    # With a width/family-compatible checkpoint, missing keys should normally be
    # zero. Keep the counts visible in case a checkpoint predates newer modules.
    info = {
        "applied": True,
        "source": os.path.abspath(checkpoint_path),
        "teacher_blocks": int(teacher_blocks),
        "student_blocks": int(student_blocks),
        "depth_map": mapping,
        "missing": list(incompat.missing_keys),
        "unexpected": list(incompat.unexpected_keys),
    }
    return info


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
            h = warp_with_flow(h, flow, base_grid)
        h = model.fuse_fwd(torch.cat([feats[t], h], dim=1))
    h_fwd = h

    h = torch.zeros_like(feats[0])
    for t in range(k - 1, c - 1, -1):
        if t < k - 1:
            flow = model.flow(lr_stack[t + 1], lr_stack[t])
            h = warp_with_flow(h, flow, base_grid)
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


@dataclass
class _Source:
    kind: str
    path: str
    frames: Optional[List[str]] = None
    count: int = 0


class CalibrationSampler:
    """Random same-crop T-frame windows from videos/image sequences in lr_root."""

    def __init__(self, lr_root: str, T: int, crop: int, seed: int = 1234):
        self.lr_root = lr_root
        self.T = T
        self.crop = crop
        self.rng = random.Random(seed)
        self.sources: List[_Source] = []
        self._caps = {}
        self._scan()
        if not self.sources:
            raise RuntimeError(f"No usable video/image-sequence sources found under {lr_root!r}")

    def _scan(self):
        import cv2
        for name in os.listdir(self.lr_root):
            path = os.path.join(self.lr_root, name)
            if os.path.isfile(path) and os.path.splitext(path)[1].lower() in VIDEO_EXTS:
                cap = cv2.VideoCapture(path)
                if cap.isOpened():
                    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    if n >= 1:
                        self.sources.append(_Source("video", path, count=n))
                cap.release()
            elif os.path.isdir(path):
                frames = [
                    os.path.join(path, f) for f in os.listdir(path)
                    if os.path.splitext(f)[1].lower() in IMG_EXTS
                ]
                frames.sort()
                if frames:
                    self.sources.append(_Source("images", path, frames=frames, count=len(frames)))

    def _read_video_window(self, src: _Source) -> Optional[List[np.ndarray]]:
        import cv2
        cap = self._caps.get(src.path)
        if cap is None:
            cap = cv2.VideoCapture(src.path)
            self._caps[src.path] = cap
        if not cap.isOpened():
            return None

        max_start = max(src.count - self.T, 0)
        start = self.rng.randint(0, max_start) if max_start > 0 else 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        frames = []
        for _ in range(self.T):
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not frames:
            return None
        while len(frames) < self.T:
            frames.append(frames[-1].copy())
        return frames

    def _read_image_window(self, src: _Source) -> Optional[List[np.ndarray]]:
        assert src.frames is not None
        max_start = max(len(src.frames) - self.T, 0)
        start = self.rng.randint(0, max_start) if max_start > 0 else 0
        selected = src.frames[start:start + self.T]
        if not selected:
            return None
        while len(selected) < self.T:
            selected.append(selected[-1])
        return [np.array(Image.open(p).convert("RGB"), copy=True) for p in selected]

    def sample(self) -> List[torch.Tensor]:
        # A few retries make this robust to a damaged/seek-hostile source.
        for _ in range(12):
            src = self.rng.choice(self.sources)
            frames = self._read_video_window(src) if src.kind == "video" else self._read_image_window(src)
            if not frames:
                continue
            h, w = frames[0].shape[:2]
            if any(f.shape[:2] != (h, w) for f in frames):
                continue

            ch = min(self.crop, h) if self.crop > 0 else h
            cw = min(self.crop, w) if self.crop > 0 else w
            y = self.rng.randint(0, h - ch) if h > ch else 0
            x = self.rng.randint(0, w - cw) if w > cw else 0

            out = []
            for frame in frames:
                arr = np.ascontiguousarray(frame[y:y + ch, x:x + cw])
                t = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
                out.append(t)
            return out
        raise RuntimeError("Could not sample a valid calibration window")

    def close(self):
        for cap in self._caps.values():
            try:
                cap.release()
            except Exception:
                pass
        self._caps.clear()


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
                   causal_post: bool = False, causal_post_blocks: int = 3) -> bool:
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
                steps, crop, lr, seed, feature_points, causal_post, causal_post_blocks
            ):
                student = PropVSRNet(
                    scale=scale, n_feats=n_feats, n_resblocks=student_blocks, T=T,
                    causal_post=causal_post, causal_post_blocks=causal_post_blocks,
                )
                student.load_state_dict(extract_generator_state(cached), strict=True)
                print(f"[distill] using cached {student_blocks}-block student: {out_path}")
                return student, out_path, False
        except Exception as exc:
            print(f"[distill] cached student could not be used ({type(exc).__name__}: {exc}); rebuilding")

    student = PropVSRNet(
        scale=scale, n_feats=n_feats, n_resblocks=student_blocks, T=T,
        causal_post=causal_post, causal_post_blocks=causal_post_blocks,
    )
    mapping, incompat = initialize_student_from_teacher(
        student, teacher_state, teacher_blocks, student_blocks
    )
    print(f"[distill] depth-remapped teacher {teacher_blocks} -> student {student_blocks} blocks")
    print(f"[distill] trunk map: {mapping}")
    if incompat.missing_keys:
        print(f"[distill] init missing keys: {len(incompat.missing_keys)}")

    if steps > 0:
        teacher = PropVSRNet(scale=scale, n_feats=n_feats, n_resblocks=teacher_blocks, T=T)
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
        "depth_map": mapping,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in student.state_dict().items()}
    torch.save({"G": cpu_state, "distill_meta": meta}, out_path)
    print(f"[distill] saved student checkpoint: {out_path}")
    return student, out_path, steps > 0
