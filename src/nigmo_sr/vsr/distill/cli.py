"""Produce a shallower PropVSR student from a deeper checkpoint, without running inference.

    nigmo-distill-vsr --weights G.pt --student_blocks 10 --lr_root LR --steps 100

Writes ``<weights>.distill<N>.pt`` (or ``--out``); inference picks it up from cache.
"""
import argparse
import sys

import torch

from ...common.checkpoint import load_checkpoint
from ...common.log import ensure_console_safe
from ..archs import resolve_config
from .kd import distill_propvsr
from .remap import infer_trunk_depth, load_generator_state


def main(argv=None):
    ensure_console_safe()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="teacher PropVSR checkpoint (any format)")
    ap.add_argument("--student_blocks", type=int, required=True)
    ap.add_argument("--lr_root", default="LR", help="videos / image-sequence folders to sample KD windows from")
    ap.add_argument("--T", type=int, default=None, help="window length (default: from checkpoint, else 5)")
    ap.add_argument("--steps", type=int, default=100, help="KD steps (0 = remapped init only)")
    ap.add_argument("--crop", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--out", default="", help="output path (default: <weights>.distill<N>.pt)")
    ap.add_argument("--rebuild", action="store_true", help="ignore an existing cached student")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    teacher_state, obj = load_generator_state(args.weights)
    cfg = resolve_config(load_checkpoint(args.weights), teacher_state, {"T": args.T})
    if cfg["name"] != "propvsr":
        ap.error(f"distillation supports PropVSR checkpoints only (got {cfg['name']})")
    teacher_blocks = infer_trunk_depth(teacher_state)
    if args.student_blocks >= teacher_blocks:
        ap.error(f"--student_blocks {args.student_blocks} must be smaller than the teacher's {teacher_blocks}")
    _, path, ran = distill_propvsr(
        teacher_state=teacher_state, source_weights=args.weights, lr_root=args.lr_root,
        scale=cfg["scale"], n_feats=cfg["n_feats"], teacher_blocks=teacher_blocks,
        student_blocks=args.student_blocks, T=cfg.get("T", 5), device=device, steps=max(0, args.steps),
        crop=max(0, args.crop), lr=args.lr, out_path=args.out or None, rebuild=args.rebuild, seed=args.seed,
        causal_post=cfg.get("causal_post", False), causal_post_blocks=cfg.get("causal_post_blocks", 3),
        flow_units=cfg.get("flow_units", "normalized"),
    )
    print(f"[distill] {'KD completed' if ran else 'cached student up to date'}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
