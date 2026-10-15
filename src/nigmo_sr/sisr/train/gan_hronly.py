"""HR-only GAN training: LR is synthesized on the fly by the degradation
pipeline; validates on clean and (optionally) seeded-degraded LR."""
import os
import shutil
import time

import torch
from torch.utils.data import DataLoader

from ...common.checkpoint import extract_generator_state, save_generator
from ...common.config import parse_with_config
from ...common.experiment import start_experiment
from ...common.log import log
from ...common.paths import dataset_dirs
from ...common.visualize import save_lr_aug_batch
from ...discriminators import PatchDiscriminator
from ...losses import CompositeLoss
from ...metrics import psnr
from ..archs import make_generator
from ..data import HROnlySISRDataset
from ..degradation import training_presets_path
from . import args as A
from .gan_step import gan_step, load_gan_state, make_gan_optim, save_gan_state
from .validate import format_val, validate


def build_parser():
    ap = A.base_parser(__doc__)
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
    return ap


def main(argv=None):
    args = parse_with_config(build_parser(), argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    exp_dir = start_experiment(args)
    ckpt_path = f"{exp_dir}/sisr_gan_{args.arch}_x{args.scale}.pt"
    val_dir = f"{exp_dir}/val_vis_gan/x{args.scale}"
    lr_aug_dir = f"{exp_dir}/LRaugs"
    log(f"Experiment: {args.exp_name} | dataset: {args.dataset} | device: {device}")
    # Snapshot the degradation presets this run trains with.
    shutil.copy(training_presets_path(), os.path.join(exp_dir, "degrade_presets.py"))

    # ---------------- data (HR-only tiles) ----------------
    dirs = dataset_dirs(args.host, args.data_root, args.dataset, args.colab_root)
    common = dict(hr_crop_size=args.hr_crop, scale=args.scale, degrade_pad_hr=int(args.degrade_pad_hr))
    train_ds = HROnlySISRDataset(
        hr_dir=dirs.hr, crop_mode=args.crop_mode,
        hflip_prob=0.5, vflip_prob=0.0, rot90_prob=0.0,          # shared geometric
        color_jitter_prob=args.color_jitter_prob,                  # shared color aug (HR and LR)
        cj_brightness=0.1, cj_contrast=0.1, cj_saturation=0.1, cj_hue=0.02,
        lr_degrade_prob=args.lr_degrade_prob, **common)            # LR-only random degrade
    # Validation: always clean LR (stable quality tracking), optionally also a
    # seeded degraded-LR set (robustness tracking).
    no_aug = dict(crop_mode="center", hflip_prob=0.0, vflip_prob=0.0, rot90_prob=0.0, color_jitter_prob=0.0)
    val_ds_clean = HROnlySISRDataset(hr_dir=dirs.val_hr, lr_degrade_prob=0.0, **no_aug, **common)
    val_ds_deg = None
    if args.val_degrade_prob and args.val_degrade_prob > 0:
        val_ds_deg = HROnlySISRDataset(hr_dir=dirs.val_hr, lr_degrade_prob=float(args.val_degrade_prob),
                                       deterministic_degrade_seed=int(args.val_degrade_seed), **no_aug, **common)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_dl_clean = DataLoader(val_ds_clean, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)
    val_dl_deg = (DataLoader(val_ds_deg, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)
                  if val_ds_deg is not None else None)

    # ---------------- models / optim ----------------
    G = make_generator(args).to(device)
    D = PatchDiscriminator(in_ch=3, base=args.D_base, n_layers=args.D_layers, spectral=True).to(device)
    o = make_gan_optim(G, D, args)

    if args.resume:
        start_step = load_gan_state(args.resume, G, D, o, device)
        log(f"Resumed @ step {start_step}")
    else:
        start_step = 0
        if args.pretrained:
            G.load_state_dict(extract_generator_state(torch.load(args.pretrained, map_location=device)), strict=True)
            log(f"Loaded pretrained G from {args.pretrained}")

    rec_loss = CompositeLoss(pixel_mode="l1", l_pix=args.l_pix, l_grad=args.l_grad, l_freq=args.l_freq,
                             l_perc=args.l_perc, freq_cutoff=args.freq_cutoff, variant="sisr").to(device)
    lpips_metric = None
    if args.lpips:
        from ...metrics.lpips import LPIPSWrapper
        lpips_metric = LPIPSWrapper(net=args.lpips_net, device=device)

    # ---------------- train ----------------
    G.train(); D.train()
    step = start_step
    t0 = time.time()
    ckpt_counter = 0
    while step < args.steps:
        for lr_img, hr_img in train_dl:
            step += 1
            lr_img = lr_img.to(device, non_blocking=True)
            hr_img = hr_img.to(device, non_blocking=True)

            # Save the first training batch's LR augs for quick sanity-checking
            if args.save_lr_augs and step == (start_step + 1):
                save_lr_aug_batch(lr_img, out_dir=lr_aug_dir, step=step, max_save=args.lr_aug_max_save,
                                  nrow=args.lr_aug_nrow, upscale_to=hr_img.shape[-2:])
                log(f"[LR-AUG] saved first batch @ step {step} to {lr_aug_dir}")

            r = gan_step(G, D, lr_img, hr_img, rec_loss, o, step, adv_weight=args.adv_weight,
                         adv_warmup=args.adv_warmup, fm_weight=args.fm_weight)

            if step % args.log_every == 0:
                dt = time.time() - t0
                with torch.no_grad():
                    train_psnr = psnr(r["fake"].detach().float().clamp(0, 1), hr_img.detach().float()).item()
                log(f"step {step}/{args.steps} | "
                    f"G {r['loss_G'].item():.4f} (rec {r['loss_rec'].item():.4f}, adv {r['loss_adv'].item():.4f} "
                    f"w={r['adv_w']:.1e}, fm {r['loss_fm'].item():.4f}) | D {r['loss_D'].item():.4f} | "
                    f"trainPSNR {train_psnr:.2f} | "
                    f"lrG {o.sched_G.get_last_lr()[0]:.2e} lrD {o.sched_D.get_last_lr()[0]:.2e} | "
                    f"{dt / args.log_every:.3f}s/it")
                t0 = time.time()

            if step % args.val_every == 0:
                save_dir = val_dir if step % args.val_save_every == 0 else None
                v_psnr, v_ssim, v_lpips = validate(G, val_dl_clean, device, save_dir=None, step=step,
                                                   scale=args.scale, max_save=args.val_max_save,
                                                   lpips_metric=lpips_metric)
                log(format_val("VAL/clean", step, v_psnr, v_ssim, v_lpips))
                if val_dl_deg is not None:
                    vd = validate(G, val_dl_deg, device, save_dir=save_dir, step=step, scale=args.scale,
                                  max_save=args.val_max_save, lpips_metric=lpips_metric)
                    log(format_val("VAL/degraded", step, *vd))

                snap = ckpt_path.replace(".pt", f"_{step}_GD.pt")
                save_gan_state(snap, G, D, o, step, val_psnr=v_psnr, val_ssim=v_ssim, val_lpips=v_lpips)
                ckpt_counter += 1
                if args.save_lr_augs and args.lr_aug_save_every_ckpts > 0 \
                        and ckpt_counter % args.lr_aug_save_every_ckpts == 0:
                    save_lr_aug_batch(lr_img, out_dir=lr_aug_dir, step=step, max_save=args.lr_aug_max_save,
                                      nrow=args.lr_aug_nrow, upscale_to=hr_img.shape[-2:])
                    log(f"[LR-AUG] saved batch @ step {step} (every {args.lr_aug_save_every_ckpts} ckpts) to {lr_aug_dir}")
                log(f"[CKPT] saved step snapshot: {snap}")

            if step >= args.steps:
                break

    save_gan_state(ckpt_path.replace(".pt", "_last_GD.pt"), G, D, o, step)
    save_generator(G, ckpt_path.replace(".pt", "_last_G.pt"))
    log("Done.")


if __name__ == "__main__":
    main()
