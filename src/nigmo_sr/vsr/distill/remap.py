"""Depth-remapped initialization: build a shallower PropVSR/VSRNet from a deeper
checkpoint by sampling student trunk blocks across the full teacher depth."""
from __future__ import annotations

import os
import re
from typing import Dict, List, Tuple

import torch

from ...common.checkpoint import extract_generator_state

_TRUNK_RE = re.compile(r"^trunk\.(\d+)\.")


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
