"""Argparse parsers of the SISR trainers, importable without torch (the Training Launcher
builds its form from them). Each trainer module re-exports its parser as ``build_parser``."""
from . import args as A


SUPERVISED_DOC = 'Supervised (non-GAN) SISR training on paired LR/HR with the composite loss.\n\nThe original script hard-coded its recipe (x2, 128px crops, 115 blocks, lr 2e-4,\nloss weights) inside main(); those values are now the flag defaults.'


def build_supervised_parser():
    ap = A.base_parser(SUPERVISED_DOC)
    A.add_experiment_args(ap, steps=20000, batch_size=16, hr_crop=128, scale=2)
    A.add_arch_args(ap, arch="edsr")
    A.add_loss_args(ap, l_pix=0.7, l_grad=0.15, l_freq=0.10, l_perc=0.05, freq_cutoff=0.20)
    g = ap.add_argument_group("optimizer")
    g.add_argument("--lr", type=float, default=2e-4)
    g.add_argument("--wd", type=float, default=1e-4)
    A.add_ckpt_args(ap)
    A.add_val_args(ap, val_every=1000, val_max_save=4)
    return ap


GAN_PAIRED_DOC = 'Paired LR/HR GAN training (EDSR or BlindSR UNet + spectral-norm PatchGAN).'


def build_gan_paired_parser():
    ap = A.base_parser(GAN_PAIRED_DOC)
    A.add_experiment_args(ap, steps=40000, batch_size=16, hr_crop=256, scale=None, scale_choices=None)
    A.add_arch_args(ap, arch="edsr")
    A.add_gan_args(ap)
    A.add_loss_args(ap)
    A.add_ckpt_args(ap)
    A.add_val_args(ap, val_every=1000, val_max_save=4)
    return ap


GAN_HRONLY_DOC = 'HR-only GAN training: LR is synthesized on the fly by the degradation\npipeline; validates on clean and (optionally) seeded-degraded LR.'


def build_gan_hronly_parser():
    ap = A.base_parser(GAN_HRONLY_DOC)
    A.add_experiment_args(ap, steps=40000, batch_size=16, hr_crop=256, scale=2)
    A.add_arch_args(ap, arch="blindsr_unet")
    A.add_gan_args(ap)
    A.add_loss_args(ap)
    g = ap.add_argument_group("LR synthesis")
    g.add_argument("--lr_degrade_prob", type=float, default=1.0,
                   help="probability to apply random LR degradation (else clean bicubic downsample)")
    g.add_argument("--color_jitter_prob", type=float, default=0.3)
    g.add_argument("--degrade_pad_hr", type=int, default=0,
                   help="reflect-pad HR crop by this many pixels on each side before degradation, then crop "
                        "back after (reduces edge artifacts). Recommended: 8-16 for 256 crops.")
    g.add_argument("--save_lr_augs", action="store_true", help="save some augmented LR tiles to disk for debugging")
    g.add_argument("--lr_aug_save_every_ckpts", type=int, default=1,
                   help="save LR-aug samples every N checkpoints (validation+save events)")
    g.add_argument("--lr_aug_max_save", type=int, default=8, help="max tiles to save from a batch")
    g.add_argument("--lr_aug_nrow", type=int, default=4, help="grid nrow for saved LR tiles")
    A.add_ckpt_args(ap)
    A.add_val_args(ap, val_every=1000, val_max_save=16)
    ap.add_argument("--val_degrade_prob", type=float, default=1.0,
                    help="if >0, run an additional validation on degraded LR synthesized from valHR")
    ap.add_argument("--val_degrade_seed", type=int, default=1234,
                    help="seed for deterministic degraded validation (seed + index)")
    ap.add_argument("--val_lr_dir", type=str, default=None,
                    help="optional folder of fixed pre-degraded LR tiles paired with valHR for apples-to-apples A/B benchmarks")
    return ap
