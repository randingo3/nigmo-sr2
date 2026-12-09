"""Paired LR/HR GAN training (EDSR or BlindSR UNet + spectral-norm PatchGAN)."""
import time

import torch
from torch.utils.data import DataLoader

from ...common.checkpoint import extract_generator_state, save_generator
from ...common.config import parse_with_config
from ...common.experiment import start_experiment
from ...common.log import log
from ...common.paths import dataset_dirs
from ...common.train_utils import ModelEMA
from ...discriminators import build_discriminator
from ...losses import CompositeLoss
from ..archs import make_generator
from ..data import PairedSISRDataset
from .parsers import build_gan_paired_parser as build_parser
from .gan_step import gan_step, load_gan_state, make_gan_optim, save_gan_state
from .validate import format_val, validate


def main(argv=None):
    args = parse_with_config(build_parser(), argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dirs = dataset_dirs(args.host, args.data_root, args.dataset, args.colab_root)
    train_ds = PairedSISRDataset(
        hr_dir=dirs.hr, lr_dir=dirs.lr, hr_crop_size=args.hr_crop, scale=args.scale, crop_mode=args.crop_mode,
        hflip_prob=0.5, vflip_prob=0.0, rot90_prob=0.0,
        color_jitter_prob=0.3, cj_brightness=0.1, cj_contrast=0.1, cj_saturation=0.1, cj_hue=0.02,
        blur_prob=0.0, blur_apply_to="lr_only")
    val_ds = PairedSISRDataset(hr_dir=dirs.val_hr, lr_dir=dirs.val_lr, hr_crop_size=args.hr_crop,
                               scale=args.scale, crop_mode="center",
                               hflip_prob=0.0, vflip_prob=0.0, rot90_prob=0.0,
                               color_jitter_prob=0.0, blur_prob=0.0)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=min(4, args.num_workers), pin_memory=True)

    # --scale omitted: use the scale the dataset inferred from LR/HR sizes.
    args.scale = train_ds.req_scale or args.scale or 2
    exp_dir = start_experiment(args)
    log(f"Experiment: {args.exp_name} | dataset: {args.dataset} | device: {device}")
    if args.arch == "edsr":
        ckpt_path = f"{exp_dir}/sisr_gan_x{args.scale}_r{args.n_resblocks}_f{args.n_feats}.pt"
    else:
        ckpt_path = f"{exp_dir}/sisr_gan_{args.arch}_x{args.scale}.pt"
    val_dir = f"{exp_dir}/val_vis_gan/x{args.scale}"

    G = make_generator(args).to(device)
    D = build_discriminator(getattr(args, "D_type", "patch"), in_ch=3, base=args.D_base,
                            n_layers=args.D_layers, spectral=True).to(device)
    o = make_gan_optim(G, D, args)
    ema = ModelEMA(G, decay=args.ema_decay) if getattr(args, "ema_decay", 0.0) > 0 else None

    if args.resume:
        start_step = load_gan_state(args.resume, G, D, o, device, ema=ema)
        log(f"Resumed @ step {start_step}")
    else:
        start_step = 0
        if args.pretrained:
            G.load_state_dict(extract_generator_state(torch.load(args.pretrained, map_location=device)), strict=True)
            if ema is not None:
                ema.sync_from(G)
            log(f"Loaded pretrained G from {args.pretrained}")

    rec_loss = CompositeLoss(pixel_mode="l1", l_pix=args.l_pix, l_grad=args.l_grad, l_freq=args.l_freq,
                             l_perc=args.l_perc, freq_cutoff=args.freq_cutoff, variant="sisr",
                             perceptual_variant=getattr(args, "perceptual_variant", "sisr")).to(device)
    lpips_metric = None
    if args.lpips:
        from ...metrics.lpips import LPIPSWrapper
        lpips_metric = LPIPSWrapper(net=args.lpips_net, device=device)

    G.train(); D.train()
    step = start_step
    t0 = time.time()
    while step < args.steps:
        for lr_img, hr_img in train_dl:
            step += 1
            lr_img = lr_img.to(device, non_blocking=True)
            hr_img = hr_img.to(device, non_blocking=True)
            r = gan_step(G, D, lr_img, hr_img, rec_loss, o, step, adv_weight=args.adv_weight,
                         adv_warmup=args.adv_warmup, fm_weight=args.fm_weight, ema=ema)

            if step % args.log_every == 0:
                dt = time.time() - t0
                log(f"step {step}/{args.steps} | rec {r['loss_rec'].item():.4f} | D {r['loss_D'].item():.4f} | "
                    f"adv {r['loss_adv'].item():.4f} (w={r['adv_w']:.1e}) | fm {r['loss_fm'].item():.4f} | "
                    f"lrG {o.sched_G.get_last_lr()[0]:.2e} lrD {o.sched_D.get_last_lr()[0]:.2e} | "
                    f"{dt / args.log_every:.3f}s/it")
                t0 = time.time()

            if step % args.val_every == 0:
                save_dir = val_dir if step % args.val_save_every == 0 else None
                eval_G = ema.module if ema is not None else G
                v_psnr, v_ssim, v_lpips = validate(eval_G, val_dl, device, save_dir=save_dir, step=step, scale=args.scale,
                                                   max_save=args.val_max_save, lpips_metric=lpips_metric)
                log(format_val("VAL", step, v_psnr, v_ssim, v_lpips))
                snap = ckpt_path.replace(".pt", f"_{step}_GD.pt")
                save_gan_state(snap, G, D, o, step, ema=ema, val_psnr=v_psnr, val_ssim=v_ssim, val_lpips=v_lpips)
                log(f"[CKPT] saved {snap}")

            if step >= args.steps:
                break

    save_gan_state(ckpt_path.replace(".pt", "_last_GD.pt"), G, D, o, step, ema=ema)
    save_generator(G, ckpt_path.replace(".pt", "_last_G.pt"))
    if ema is not None:
        save_generator(ema.module, ckpt_path.replace(".pt", "_last_G_ema.pt"))
    log("Done.")


if __name__ == "__main__":
    main()
