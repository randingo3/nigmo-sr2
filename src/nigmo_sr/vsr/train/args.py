"""Flags and argument validation for the VSR trainers (no torch: the Training Launcher imports this)."""
import argparse

from ...common.config import add_config_arg
from ...common.paths import add_data_location_args


def build_gan_parser():
    ap = argparse.ArgumentParser(description="VSR GAN training (VSRNet offset_attn/stack_only, PropVSR, PropVSR+causal).")
    add_config_arg(ap)
    # data
    add_data_location_args(ap)
    g = ap.add_argument_group("data")
    g.add_argument('--scale', type=int, default=2)
    g.add_argument('--hr_crop', type=int, default=128)
    g.add_argument('--seq_len', type=int, default=None)
    g.add_argument('--T', type=int, default=5)
    g.add_argument('--color_aug', action='store_true')

    # training
    g = ap.add_argument_group("training")
    g.add_argument('--batch', type=int, default=4)
    g.add_argument('--steps', type=int, default=200000)
    g.add_argument('--val_every', type=int, default=2000)
    g.add_argument('--print_every', type=int, default=100)
    g.add_argument('--num_workers', type=int, default=4)
    g.add_argument('--amp', action='store_true')
    g.add_argument('--grad_clip', type=float, default=1.0)
    g.add_argument('--ema_decay', type=float, default=0.999, help='Generator EMA decay (0 disables)')

    # generator arch
    g = ap.add_argument_group("generator")
    g.add_argument('--n_feats', type=int, default=64)
    g.add_argument('--n_resblocks', type=int, default=115)
    g.add_argument('--align_feats', type=int, default=64, help='unused; kept for legacy CLI/config compatibility')
    g.add_argument('--temporal_mode', type=str, default='offset_attn', choices=['offset_attn','stack_only','propagation'])
    g.add_argument('--flow_units', type=str, default=None, choices=['pixels', 'normalized'],
                    help='PropVSR flow coordinate convention (default: pixels for new runs; auto-matched on --resume).')
    g.add_argument('--flow_type', type=str, default='simple', choices=['simple', 'pyramid'],
                    help='Optical flow / alignment module: single-scale (legacy) or 3-level coarse-to-fine pyramid.')
    g.add_argument('--global_residual', action='store_true',
                    help='Add bicubic LR skip connection to VSRNet/PropVSR output (opt-in for new runs).')
    g.add_argument('--causal_post', action='store_true',
                    help='Enable causal recurrent post-trunk temporal refinement (PropVSR only).')
    g.add_argument('--causal_occlusion', action='store_true',
                    help='Feed warp-confidence/occlusion map + hard scene-cut reset into causal post-trunk refiner.')
    g.add_argument('--causal_post_blocks', type=int, default=3,
                    help='Residual blocks in the lightweight causal post-trunk refiner.')
    g.add_argument('--causal_unroll', type=int, default=5,
                    help='Consecutive reconstructed outputs carried through causal post state during training (recommended 5-7).')
    g.add_argument('--causal_bptt', type=int, default=3,
                    help='Final outputs in --causal_unroll that retain generator autograd; 0 = full unroll. Earlier outputs are recurrent burn-in.')
    g.add_argument('--freeze_spatial', type=int, default=0,
                    help='For causal-post training, freeze trunk/ups/tail for the first N steps of this run (after resume point); 0 disables.')
    g.add_argument('--freeze_pre_temporal', type=int, default=0,
                    help='For causal-post training, freeze feat/flow/fuse_fwd/fuse_bwd/fuse_center for the first N steps of this run (after resume point); 0 disables.')
    g.add_argument('--lr_post_mult', type=float, default=1.0,
                    help='Optional LR multiplier for post_refine parameters (1.0 keeps the legacy single optimizer group).')

    # opt
    g = ap.add_argument_group("optimizer")
    g.add_argument('--lr_G', type=float, default=2e-4)
    g.add_argument('--lr_D', type=float, default=2e-4)
    g.add_argument('--wd', type=float, default=1e-4)

    # losses
    g = ap.add_argument_group("reconstruction / temporal loss")
    g.add_argument('--l_pix', type=float, default=0.5)
    g.add_argument('--l_grad', type=float, default=0.05)
    g.add_argument('--l_freq', type=float, default=0.05)
    g.add_argument('--l_perc', type=float, default=0.10)
    g.add_argument('--freq_cutoff', type=float, default=0.20)
    g.add_argument('--l_temp', type=float, default=0.1)
    g.add_argument('--l_hf_temp_delta', type=float, default=0.0,
                    help='Weight for paired-GT high-frequency temporal-delta supervision; 0 preserves old behavior.')

    # GAN
    g = ap.add_argument_group("GAN")
    g.add_argument('--adv_weight', type=float, default=1e-3)
    g.add_argument('--fm_weight', type=float, default=10.0)
    g.add_argument('--adv_weight_t', type=float, default=1e-3)
    g.add_argument('--fm_weight_t', type=float, default=10.0)
    g.add_argument('--adv_warmup', type=int, default=3000)
    g.add_argument('--D_type', type=str, default='patch', choices=['patch', 'unet'],
                    help='Discriminator architecture: PatchGAN or Real-ESRGAN Spectral-Norm U-Net.')
    g.add_argument('--D_base', type=int, default=64)
    g.add_argument('--D_layers', type=int, default=4)
    g.add_argument('--temporal_disc_mode', type=str, default='rgb', choices=['rgb','delta'],
                    help='Dt input: legacy RGB triplets or [center, center-prev, next-center] temporal deltas.')

    # ckpt / resume
    g = ap.add_argument_group("checkpoints / validation")
    g.add_argument('--pretrained', type=str, default=None)
    g.add_argument('--distill', action='store_true', help='When --pretrained is deeper than --n_resblocks, initialize the smaller G by remapping its trunk across the full teacher depth (initialization only; no KD steps).')
    g.add_argument("--load_pretrained_D", action="store_true", help="If set, also load D weights from the pretrained checkpoint (no opt/sched).")
    g.add_argument('--resume', type=str, default=None)

    g.add_argument('--val_save_dir', type=str, default=None, help=argparse.SUPPRESS)  # ignored (as before)
    g.add_argument('--val_save_every', type=int, default=2000)
    g.add_argument('--val_max_save', type=int, default=30)
    g.add_argument("--val_crop", type=int, default=0, help="HR crop size for validation; 0 = full frame")
    g.add_argument('--lpips', action='store_true')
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
    g = ap.add_argument_group("experiment")
    g.add_argument("--exp_name", "--expname", dest="exp_name", type=str, default="vsr_gan_exp")
    g.add_argument("--out_root", type=str, default="checkpoints")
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
    elif args.freeze_spatial or args.freeze_pre_temporal or args.lr_post_mult != 1.0 or args.causal_occlusion:
        ap.error("--freeze_spatial/--freeze_pre_temporal/--lr_post_mult/--causal_occlusion require --causal_post.")


BASICVSRPP_DOC = 'BasicVSR++ training (Charbonnier loss, SPyNet warm-up freeze, cosine LR).\n\n    nigmo-train-vsr basicvsrpp --config configs/vsr/basicvsrpp_x2.yaml --exp_name X --dataset Y'


def build_basicvsrpp_parser():
    ap = argparse.ArgumentParser(description=BASICVSRPP_DOC)
    add_config_arg(ap)

    # repo/data conventions
    add_data_location_args(ap)
    g = ap.add_argument_group("experiment")
    g.add_argument("--exp_name", "--expname", dest="exp_name", type=str, default="basicvsrpp_exp")
    g.add_argument("--out_root", type=str, default="checkpoints")

    # architecture: official c64n7-ish defaults
    g = ap.add_argument_group("architecture (official c64n7-ish defaults)")
    g.add_argument("--scale", type=int, default=2, choices=[1, 2, 4])
    g.add_argument("--mid_channels", type=int, default=64)
    g.add_argument("--num_blocks", type=int, default=7, help="Residual blocks in EACH of the four propagation branches")
    g.add_argument("--feat_blocks", type=int, default=5)
    g.add_argument("--reconstruction_blocks", type=int, default=5)
    g.add_argument("--deform_groups", type=int, default=16)
    g.add_argument("--max_residue_magnitude", type=float, default=10.0)
    g.add_argument(
        "--propagation_mode",
        choices=["native", "output_quarter"],
        default="native",
        help=("native: temporal grid at LR/input resolution; output_quarter: "
              "temporal grid at one-quarter final output resolution"),
    )

    # clips / augmentation
    g = ap.add_argument_group("clips / augmentation")
    g.add_argument("--T", type=int, default=30, help="Training clip length; official REDS BasicVSR++ uses 30")
    g.add_argument("--interval", type=int, default=1)
    g.add_argument("--hr_crop", type=int, default=256)
    g.add_argument("--batch", type=int, default=1)
    g.add_argument("--num_workers", type=int, default=6)
    g.add_argument("--no_hflip", action="store_true")
    g.add_argument("--no_vflip", action="store_true")
    g.add_argument("--no_transpose", action="store_true")
    g.add_argument("--no_temporal_reverse", action="store_true")

    # training recipe
    g = ap.add_argument_group("training recipe")
    g.add_argument("--steps", type=int, default=600000)
    g.add_argument("--lr", type=float, default=1e-4)
    g.add_argument("--spynet_lr_mult", type=float, default=0.25)
    g.add_argument("--fix_spynet", type=int, default=5000)
    g.add_argument("--wd", type=float, default=0.0)
    g.add_argument("--charb_eps", type=float, default=1e-6)
    g.add_argument("--amp", action="store_true")
    g.add_argument("--grad_clip", type=float, default=0.0, help="0 disables clipping")
    g.add_argument("--eta_min", type=float, default=1e-7)
    g.add_argument("--ema_decay", type=float, default=0.999, help="Generator EMA decay (0 disables)")

    # optional perceptual / GAN objectives (all 0 by default = pure Charbonnier)
    g = ap.add_argument_group("optional perceptual / GAN losses (0 disables)")
    g.add_argument("--l_pix", type=float, default=1.0, help="Weight on Charbonnier pixel loss")
    g.add_argument("--l_grad", type=float, default=0.0)
    g.add_argument("--l_freq", type=float, default=0.0)
    g.add_argument("--l_perc", type=float, default=0.0)
    g.add_argument("--freq_cutoff", type=float, default=0.20)
    g.add_argument("--adv_weight", type=float, default=0.0, help="> 0 enables spatial PatchGAN discriminator")
    g.add_argument("--fm_weight", type=float, default=0.0, help="Discriminator feature matching weight (when adv_weight > 0)")
    g.add_argument("--adv_warmup", type=int, default=3000)
    g.add_argument("--lr_D", type=float, default=1e-4)
    g.add_argument("--D_type", type=str, default="patch", choices=["patch", "unet"],
                   help="Discriminator architecture when adv_weight > 0")
    g.add_argument("--D_base", type=int, default=64)
    g.add_argument("--D_layers", type=int, default=4)

    # optional HR-only blind degradation pipeline
    g = ap.add_argument_group("HR-only training (LR synthesized by vsr/degradation/presets/training.py)")
    g.add_argument("--hr_only", action="store_true",
                   help="train from HR/ and valHR/ sequences only; LR comes from video degradation presets")
    g.add_argument("--lr_degrade_prob", type=float, default=1.0)
    g.add_argument("--degrade_preset", type=str, default=None)
    g.add_argument("--degrade_pad_hr", type=int, default=0)
    g.add_argument("--val_degrade_prob", type=float, default=1.0)
    g.add_argument("--val_degrade_seed", type=int, default=1234)

    # pretrained/resume
    g = ap.add_argument_group("checkpoints")
    g.add_argument(
        "--spynet_weights",
        type=str,
        default="auto",
        help="'auto' downloads official BasicVSR SPyNet; 'none' trains it from scratch; or give local path",
    )
    g.add_argument("--pretrained", type=str, default=None, help="Repo-native BasicVSR++ generator/checkpoint")
    g.add_argument("--resume", type=str, default=None)

    # logging / validation
    g = ap.add_argument_group("logging / validation")
    g.add_argument("--print_every", type=int, default=100)
    g.add_argument("--val_every", type=int, default=500)
    g.add_argument("--val_save_every", type=int, default=500)
    g.add_argument("--val_crop", type=int, default=256)
    g.add_argument("--val_seq_len", type=int, default=None)
    g.add_argument("--val_max_save", type=int, default=30)

    return ap
