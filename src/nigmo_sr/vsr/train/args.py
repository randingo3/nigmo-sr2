"""Flags and argument validation for the VSR trainers."""
import argparse

from ...common.config import add_config_arg
from ...common.paths import add_data_location_args


def build_gan_parser():
    ap = argparse.ArgumentParser(description="VSR GAN training (VSRNet offset_attn/stack_only, PropVSR, PropVSR+causal).")
    add_config_arg(ap)
    # data
    add_data_location_args(ap)
    ap.add_argument('--scale', type=int, default=2)
    ap.add_argument('--hr_crop', type=int, default=128)
    ap.add_argument('--seq_len', type=int, default=None)
    ap.add_argument('--T', type=int, default=5)
    ap.add_argument('--color_aug', action='store_true')

    # training
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--steps', type=int, default=200000)
    ap.add_argument('--val_every', type=int, default=2000)
    ap.add_argument('--print_every', type=int, default=100)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--grad_clip', type=float, default=1.0)

    # generator arch
    ap.add_argument('--n_feats', type=int, default=64)
    ap.add_argument('--n_resblocks', type=int, default=115)
    ap.add_argument('--align_feats', type=int, default=64)
    ap.add_argument('--temporal_mode', type=str, default='offset_attn', choices=['offset_attn','stack_only','propagation'])
    ap.add_argument('--causal_post', action='store_true',
                    help='Enable causal recurrent post-trunk temporal refinement (PropVSR only).')
    ap.add_argument('--causal_post_blocks', type=int, default=3,
                    help='Residual blocks in the lightweight causal post-trunk refiner.')
    ap.add_argument('--causal_unroll', type=int, default=5,
                    help='Consecutive reconstructed outputs carried through causal post state during training (recommended 5-7).')
    ap.add_argument('--causal_bptt', type=int, default=3,
                    help='Final outputs in --causal_unroll that retain generator autograd; 0 = full unroll. Earlier outputs are recurrent burn-in.')
    ap.add_argument('--freeze_spatial', type=int, default=0,
                    help='For causal-post training, freeze trunk/ups/tail for the first N steps of this run (after resume point); 0 disables.')
    ap.add_argument('--freeze_pre_temporal', type=int, default=0,
                    help='For causal-post training, freeze feat/flow/fuse_fwd/fuse_bwd/fuse_center for the first N steps of this run (after resume point); 0 disables.')
    ap.add_argument('--lr_post_mult', type=float, default=1.0,
                    help='Optional LR multiplier for post_refine parameters (1.0 keeps the legacy single optimizer group).')

    # opt
    ap.add_argument('--lr_G', type=float, default=2e-4)
    ap.add_argument('--lr_D', type=float, default=2e-4)
    ap.add_argument('--wd', type=float, default=1e-4)

    # losses
    ap.add_argument('--l_pix', type=float, default=0.5)
    ap.add_argument('--l_grad', type=float, default=0.05)
    ap.add_argument('--l_freq', type=float, default=0.05)
    ap.add_argument('--l_perc', type=float, default=0.10)
    ap.add_argument('--freq_cutoff', type=float, default=0.20)
    ap.add_argument('--l_temp', type=float, default=0.1)
    ap.add_argument('--l_hf_temp_delta', type=float, default=0.0,
                    help='Weight for paired-GT high-frequency temporal-delta supervision; 0 preserves old behavior.')

    # GAN
    ap.add_argument('--adv_weight', type=float, default=1e-3)
    ap.add_argument('--fm_weight', type=float, default=10.0)
    ap.add_argument('--adv_weight_t', type=float, default=1e-3)
    ap.add_argument('--fm_weight_t', type=float, default=10.0)
    ap.add_argument('--adv_warmup', type=int, default=3000)
    ap.add_argument('--D_base', type=int, default=64)
    ap.add_argument('--D_layers', type=int, default=4)
    ap.add_argument('--temporal_disc_mode', type=str, default='rgb', choices=['rgb','delta'],
                    help='Dt input: legacy RGB triplets or [center, center-prev, next-center] temporal deltas.')

    # ckpt / resume
    ap.add_argument('--pretrained', type=str, default=None)
    ap.add_argument('--distill', action='store_true', help='When --pretrained is deeper than --n_resblocks, initialize the smaller G by remapping its trunk across the full teacher depth (initialization only; no KD steps).')
    ap.add_argument("--load_pretrained_D", action="store_true", help="If set, also load D weights from the pretrained checkpoint (no opt/sched).")
    ap.add_argument('--resume', type=str, default=None)

    ap.add_argument('--val_save_dir', type=str, default=None, help=argparse.SUPPRESS)  # ignored (as before)
    ap.add_argument('--val_save_every', type=int, default=2000)
    ap.add_argument('--val_max_save', type=int, default=30)
    ap.add_argument("--val_crop", type=int, default=0, help="HR crop size for validation; 0 = full frame")
    ap.add_argument('--lpips', action='store_true')
    # HR-only training: LR clips synthesized from HR by video degradation presets
    g = ap.add_argument_group("HR-only training (LR synthesized by vsr/degradation/presets/training.py)")
    g.add_argument("--hr_only", action="store_true",
                   help="train from HR/ and valHR/ sequences only; LR comes from the video degradation presets")
    g.add_argument("--lr_degrade_prob", type=float, default=1.0,
                   help="probability a training clip is degraded (else clean bicubic downscale)")
    g.add_argument("--degrade_preset", type=str, default=None,
                   help="use one named preset instead of a random preset per clip")
    g.add_argument("--degrade_pad_hr", type=int, default=0,
                   help="reflect-pad HR by this many pixels before degrading, then crop back (fewer edge artifacts)")
    g.add_argument("--hflip_prob", type=float, default=0.5, help="HR-only: horizontal flip probability (whole clip)")
    g.add_argument("--val_degrade_prob", type=float, default=1.0,
                   help="HR-only: if > 0, also validate on seeded degraded LR (clean LR is always validated)")
    g.add_argument("--val_degrade_seed", type=int, default=1234)
    g.add_argument("--save_lr_augs", action="store_true", help="HR-only: save the first batch's LR/HR windows")
    ap.add_argument("--exp_name", "--expname", dest="exp_name", type=str, default="vsr_gan_exp")
    ap.add_argument("--out_root", type=str, default="checkpoints")
    return ap


def validate_gan_args(ap, args):
    if args.hr_only and args.hr_crop % args.scale:
        ap.error("--hr_crop must be divisible by --scale for --hr_only.")
    if args.degrade_preset:
        from ..degradation import load_training_presets
        if args.degrade_preset not in load_training_presets():
            ap.error(f"--degrade_preset {args.degrade_preset!r} is not in vsr/degradation/presets/training.py")

    if args.distill and not args.pretrained and not args.resume:
        ap.error("--distill requires --pretrained (unless --resume is being used, in which case distill is ignored).")
    if args.causal_post and args.temporal_mode != "propagation":
        ap.error("--causal_post is currently supported only with --temporal_mode propagation.")
    if args.causal_post_blocks < 0:
        ap.error("--causal_post_blocks must be >= 0.")
    if args.causal_post and args.T < 3:
        ap.error("--causal_post requires --T >= 3 so a previous center frame is available.")
    if args.causal_post:
        if args.causal_unroll < 3:
            ap.error("--causal_unroll must be >= 3 for temporal training.")
        if args.causal_bptt < 0 or args.causal_bptt > args.causal_unroll:
            ap.error("--causal_bptt must be 0 or <= --causal_unroll.")
        if args.causal_bptt in (1, 2):
            ap.error("--causal_bptt should be 0 (full) or >= 3 so temporal losses/discriminator have a triplet.")
        if args.freeze_spatial < 0 or args.freeze_pre_temporal < 0:
            ap.error("freeze step counts must be >= 0.")
        if args.lr_post_mult <= 0:
            ap.error("--lr_post_mult must be > 0.")
    elif args.freeze_spatial or args.freeze_pre_temporal or args.lr_post_mult != 1.0:
        ap.error("--freeze_spatial/--freeze_pre_temporal/--lr_post_mult require --causal_post.")
