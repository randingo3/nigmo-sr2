"""VSR inference over every video file and image-sequence folder in ``--lr_root``.

Works for VSRNet, PropVSR (incl. causal refiner) and BasicVSR++ checkpoints;
the architecture is read from the checkpoint, so size flags are only needed to
override it (e.g. ``--n_resblocks`` + ``--distill`` to shrink a PropVSR).

    nigmo-infer-vsr --weights G.pt --lr_root LR --out_root results --precision fp16
"""
import argparse
import os
import sys

import torch

from ...common.image_io import is_image
from ...common.log import ensure_console_safe
from ...common.runtime import maybe_compile_model
from ...common.video_io import is_video
from .loader import DistillOptions, load_vsr_model
from .runner import ChunkedStrategy, SlidingStrategy, process_image_sequence, process_video


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=str, required=True, help="generator weights / checkpoint (any format)")
    ap.add_argument("--lr_root", type=str, default="LR", help="input folder: videos and/or image-sequence folders")
    ap.add_argument("--out_root", type=str, default="results")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--precision", type=str, default="fp16", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--out_img_ext", type=str, default="png", choices=["png", "webp"])
    ap.add_argument("--max_seq_len", type=int, default=0,
                    help="sliding models: process long videos in segments of N frames (0 = whole video)")

    g = ap.add_argument_group("architecture overrides (default: read from checkpoint)")
    g.add_argument("--T", type=int, default=None, help="window length for VSRNet/PropVSR (default: checkpoint, else 5)")
    g.add_argument("--scale", type=int, default=None)
    g.add_argument("--n_feats", type=int, default=None)
    g.add_argument("--n_resblocks", type=int, default=None, help="PropVSR: smaller than the checkpoint needs --distill")
    g.add_argument("--temporal_mode", type=str, default=None, choices=["offset_attn", "stack_only", "propagation"],
                   help="kept for old command lines; the checkpoint decides")
    g.add_argument("--align_feats", type=int, default=None, help="unused; kept for old command lines")
    g.add_argument("--lr_train_crop", type=int, default=None,
                   help="VSRNet offset_attn: LR crop it was trained at (default: checkpoint, else 64)")
    g.add_argument("--causal_post", action="store_true", default=None,
                   help="force-enable the causal refiner (zero-init identity if the checkpoint has none)")
    g.add_argument("--causal_post_blocks", type=int, default=None)
    g.add_argument("--flow_units", type=str, default=None, choices=["pixels", "normalized"],
                   help="PropVSR flow units (default: read from checkpoint; legacy checkpoints use normalized)")

    g = ap.add_argument_group("BasicVSR++")
    g.add_argument("--chunk", type=int, default=30, help="frames per chunk (0 = whole clip at once)")
    g.add_argument("--overlap", type=int, default=6, help="overlap frames between chunks")
    # Only used for old BasicVSR++ checkpoints without embedded architecture metadata.
    for name, typ in (("mid_channels", int), ("num_blocks", int), ("feat_blocks", int),
                      ("reconstruction_blocks", int), ("deform_groups", int), ("max_residue_magnitude", float)):
        g.add_argument(f"--{name}", type=typ, default=None, help="fallback for checkpoints without arch metadata")
    g.add_argument("--propagation_mode", choices=["native", "output_quarter"], default=None,
                   help="fallback for checkpoints without arch metadata")

    g = ap.add_argument_group("PropVSR depth distillation (with --n_resblocks < checkpoint depth)")
    g.add_argument("--distill", action="store_true")
    g.add_argument("--distill_steps", type=int, default=100, help="KD steps (0 = remapped init only)")
    g.add_argument("--distill_root", type=str, default="", help="KD input root (default: --lr_root)")
    g.add_argument("--distill_crop", type=int, default=64)
    g.add_argument("--distill_lr", type=float, default=2e-5)
    g.add_argument("--distill_out", type=str, default="")
    g.add_argument("--distill_rebuild", action="store_true")
    g.add_argument("--distill_seed", type=int, default=1234, help="Random seed for LR-window/crop sampling during KD")

    g = ap.add_argument_group("torch.compile")
    g.add_argument("--compile_mode", type=str, default="off",
                   choices=["off", "default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
                   help="max-autotune-no-cudagraphs is recommended for PropVSR")
    g.add_argument("--compile_force", action="store_true", help="Attempt torch.compile even on native Windows CUDA")
    return ap


def main(argv=None):
    ensure_console_safe()
    args = build_parser().parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    if args.precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        print("[precision] bf16 unsupported; using fp16")
        args.precision = "fp16"

    overrides = dict(T=args.T, scale=args.scale, n_feats=args.n_feats, n_resblocks=args.n_resblocks,
                     lr_train_crop=args.lr_train_crop, causal_post=args.causal_post,
                     causal_post_blocks=args.causal_post_blocks, flow_units=args.flow_units)
    distill = None
    if args.distill:
        distill = DistillOptions(lr_root=args.distill_root or args.lr_root, steps=args.distill_steps,
                                 crop=args.distill_crop, lr=args.distill_lr, out=args.distill_out,
                                 rebuild=args.distill_rebuild, seed=args.distill_seed)
    fallbacks = {k: getattr(args, k) for k in ("mid_channels", "num_blocks", "feat_blocks", "reconstruction_blocks",
                                                "deform_groups", "max_residue_magnitude", "propagation_mode")}
    G, cfg = load_vsr_model(args.weights, device, args.precision, overrides, distill, fallbacks)

    if cfg["name"] == "basicvsrpp":
        strategy = ChunkedStrategy(chunk=args.chunk, overlap=args.overlap, precision=args.precision)
    else:
        G = maybe_compile_model(G, device, args.compile_mode, args.compile_force)
        strategy = SlidingStrategy(T=int(cfg.get("T", 5)), precision=args.precision)

    os.makedirs(args.out_root, exist_ok=True)
    entries = [os.path.join(args.lr_root, f) for f in sorted(os.listdir(args.lr_root))]
    videos = [p for p in entries if os.path.isfile(p) and is_video(p)]
    seqs = [p for p in entries if os.path.isdir(p) and any(is_image(f) for f in os.listdir(p))]

    max_seq_len = args.max_seq_len if cfg["name"] != "basicvsrpp" else 0
    for vp in videos:
        base = os.path.splitext(os.path.basename(vp))[0]
        process_video(G, device, vp, os.path.join(args.out_root, f"{base}.avi"), strategy, max_seq_len)
    for sp in seqs:
        process_image_sequence(G, device, sp, os.path.join(args.out_root, os.path.basename(sp)), strategy,
                               args.out_img_ext)
    print("[done] Inference complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
