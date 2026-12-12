"""Argparse groups shared by the SISR trainers (each trainer composes the ones it needs)."""
import argparse

from ...common.config import add_config_arg
from ...common.paths import add_data_location_args


def base_parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    add_config_arg(ap)
    return ap


def add_experiment_args(ap, *, steps=40000, batch_size=16, hr_crop=256, scale=2, scale_choices=(1, 2, 4)):
    add_data_location_args(ap)
    g = ap.add_argument_group("experiment")
    g.add_argument("--exp_name", "--expname", dest="exp_name", type=str, required=True,
                   help="run name; outputs go to <out_root>/<exp_name>")
    g.add_argument("--out_root", type=str, default="checkpoints")
    g.add_argument("--scale", type=int, default=scale, choices=list(scale_choices) if scale_choices else None)
    g.add_argument("--hr_crop", type=int, default=hr_crop)
    g.add_argument("--crop_mode", type=str, default="random", choices=["random", "center"])
    g.add_argument("--batch_size", type=int, default=batch_size)
    g.add_argument("--steps", type=int, default=steps)
    g.add_argument("--num_workers", type=int, default=8)
    g.add_argument("--ema_decay", type=float, default=0.999, help="Generator EMA decay (0 disables)")
    return g


def add_arch_args(ap, *, arch="edsr", n_resblocks=115, n_feats=64, model_preset="large"):
    g = ap.add_argument_group("generator")
    g.add_argument("--arch", type=str, default=arch, choices=["edsr", "blindsr_unet", "plksr", "hat", "dat"])
    g.add_argument("--n_feats", type=int, default=n_feats, help="EDSR only")
    g.add_argument("--n_resblocks", type=int, default=n_resblocks, help="EDSR only")
    g.add_argument("--kernelsize", type=int, default=3, help="EDSR head kernel size")
    g.add_argument("--global_residual", action="store_true", help="EDSR only: add bicubic skip connection")
    g.add_argument("--upsample_act", action="store_true", help="EDSR only: ReLU after each PixelShuffle stage")
    g.add_argument("--model_preset", type=str, default=model_preset, choices=["tiny", "small", "large", "xl"],
                   help="Size preset for blindsr_unet / plksr / hat / dat")
    g.add_argument("--base_ch", type=int, default=0, help="override preset base channels for blindsr_unet")
    g.add_argument("--bottleneck_depth", type=int, default=0, help="override preset bottleneck depth")
    g.add_argument("--cond_dim", type=int, default=0, help="override preset degradation embedding dim")
    g.add_argument("--attn_heads", type=int, default=0, help="override preset bottleneck attention heads")
    g.add_argument("--attn_window", type=int, default=0, help="override preset bottleneck attention window size")
    g.add_argument("--attn_every", type=int, default=0, help="insert attention every N bottleneck blocks")
    g.add_argument("--dropout", type=float, default=0.0)
    g.add_argument("--expansion", type=float, default=2.0)
    g.add_argument("--dw_kernel_size", type=int, default=5)
    g.add_argument("--upsample_mode", type=str, default="pixelshuffle", choices=["pixelshuffle", "interp"])
    g.add_argument("--use_rpb", action="store_true", help="BlindSR UNet: 2D relative positional bias in window attention")
    g.add_argument("--use_shifted_window", action="store_true", help="BlindSR UNet: alternating shifted-window attention (SW-MSA)")
    g.add_argument("--icnr_init", action="store_true", help="ICNR initialization for PixelShuffle layers")
    g.add_argument("--plk_dim", type=int, default=0, help="PLKSR: override preset channel width")
    g.add_argument("--plk_n_blocks", type=int, default=0, help="PLKSR: override preset block count")
    g.add_argument("--plk_kernel_size", type=int, default=0, help="PLKSR: override large-kernel size (odd)")
    g.add_argument("--plk_split_ratio", type=float, default=0.0, help="PLKSR: override partial large-kernel channel fraction")
    g.add_argument("--plk_ccm_ratio", type=float, default=0.0, help="PLKSR: override DCM expansion ratio")
    g.add_argument("--plk_no_ea", action="store_true", help="PLKSR: disable element-wise attention gating")
    g.add_argument("--embed_dim", type=int, default=0, help="HAT / DAT: override preset embed_dim")
    g.add_argument("--window_size", type=int, default=0, help="HAT: override preset window_size")
    g.add_argument("--overlap_ratio", type=float, default=0.0, help="HAT: override OCAB overlap_ratio")
    g.add_argument("--split_h", type=int, default=0, help="DAT: override rectangular spatial split height")
    g.add_argument("--split_w", type=int, default=0, help="DAT: override rectangular spatial split width")
    g.add_argument("--use_checkpoint", action="store_true", help="HAT / DAT: enable activation gradient checkpointing per group")
    g.add_argument("--no_checkpoint", action="store_true", help="HAT / DAT: disable gradient checkpointing (overrides config YAML)")
    return g


def add_loss_args(ap, *, l_pix=0.5, l_grad=0.05, l_freq=0.05, l_perc=0.10, freq_cutoff=0.20):
    g = ap.add_argument_group("reconstruction loss")
    g.add_argument("--l_pix", type=float, default=l_pix)
    g.add_argument("--l_grad", type=float, default=l_grad)
    g.add_argument("--l_freq", type=float, default=l_freq)
    g.add_argument("--l_perc", type=float, default=l_perc)
    g.add_argument("--perceptual_variant", type=str, default="sisr", choices=["sisr", "vsr", "vgg54"],
                   help="VGG19 perceptual loss variant (vgg54 = 5-layer Real-ESRGAN style)")
    g.add_argument("--freq_cutoff", type=float, default=freq_cutoff)
    return g


def add_gan_args(ap):
    g = ap.add_argument_group("GAN")
    g.add_argument("--lr_G", type=float, default=1e-4)
    g.add_argument("--lr_D", type=float, default=1e-4)
    g.add_argument("--wd", type=float, default=1e-4)
    g.add_argument("--adv_weight", type=float, default=1e-3)
    g.add_argument("--fm_weight", type=float, default=10.0)
    g.add_argument("--adv_warmup", type=int, default=3000)
    g.add_argument("--D_type", type=str, default="patch", choices=["patch", "unet"],
                   help="Discriminator architecture: PatchGAN or Real-ESRGAN Spectral-Norm U-Net")
    g.add_argument("--D_base", type=int, default=64)
    g.add_argument("--D_layers", type=int, default=4)
    return g


def add_ckpt_args(ap):
    g = ap.add_argument_group("checkpoints")
    g.add_argument("--pretrained", type=str, default=None, help="generator weights to start from (any format)")
    g.add_argument("--resume", type=str, default=None, help="full training checkpoint to resume exactly")
    return g


def add_val_args(ap, *, val_every=1000, val_max_save=4, log_every=100):
    g = ap.add_argument_group("validation / logging")
    g.add_argument("--val_every", type=int, default=val_every)
    g.add_argument("--val_save_every", type=int, default=val_every)
    g.add_argument("--val_max_save", type=int, default=val_max_save)
    g.add_argument("--log_every", type=int, default=log_every, help="print/log every N steps")
    g.add_argument("--lpips", action="store_true")
    g.add_argument("--lpips_net", type=str, default="vgg", choices=["vgg", "alex", "squeeze"])
    # Old trainers accepted this but always overwrote it; kept so old command lines still parse.
    g.add_argument("--val_save_dir", type=str, default=None, help=argparse.SUPPRESS)
    return g
