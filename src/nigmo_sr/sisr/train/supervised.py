"""Supervised (non-GAN) SISR training on paired LR/HR with the composite loss.

The original script hard-coded its recipe (x2, 128px crops, 115 blocks, lr 2e-4,
loss weights) inside main(); those values are now the flag defaults.
"""
import time

import torch
from torch.utils.data import DataLoader

from ...common.checkpoint import extract_generator_state, save_ckpt
from ...common.config import parse_with_config
from ...common.experiment import start_experiment
from ...common.log import log
from ...common.paths import dataset_dirs
from ...common.runtime import grad_scaler, scaler_step_and_update, train_autocast
from ...common.train_utils import ModelEMA
from ...losses import CompositeLoss
from ..archs import make_generator
from ..data import PairedSISRDataset
from .parsers import build_supervised_parser as build_parser
from .validate import format_val, validate


def main(argv=None):
    ap = build_parser()
    args = parse_with_config(ap, argv)
    if args.resume and args.pretrained:
        ap.error("Use either --resume or --pretrained, not both.")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dirs = dataset_dirs(args.host, args.data_root, args.dataset, args.colab_root)
    train_ds = PairedSISRDataset(
        hr_dir=dirs.hr, lr_dir=dirs.lr, hr_crop_size=args.hr_crop, scale=args.scale, crop_mode=args.crop_mode,
        hflip_prob=0.5, vflip_prob=0.0, rot90_prob=0.0,
        color_jitter_prob=0.3,  # mild jitter applied to both HR & LR
        cj_brightness=0.1, cj_contrast=0.1, cj_saturation=0.1, cj_hue=0.02,
        blur_prob=0.0, blur_apply_to="lr_only")
    val_ds = PairedSISRDataset(hr_dir=dirs.val_hr, lr_dir=dirs.val_lr, hr_crop_size=args.hr_crop,
                               scale=args.scale, crop_mode="center", antialias=True,
                               hflip_prob=0.0, vflip_prob=0.0, rot90_prob=0.0,
                               color_jitter_prob=0.0, blur_prob=0.0)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=min(4, args.num_workers), pin_memory=True)

    exp_dir = start_experiment(args)
    ckpt_path = f"{exp_dir}/sisr_x{args.scale}_r{args.n_resblocks}_f{args.n_feats}.pt"
    val_dir = f"{exp_dir}/val_vis"

    model = make_generator(args).to(device)
    ema = ModelEMA(model, decay=args.ema_decay) if getattr(args, "ema_decay", 0.0) > 0 else None
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.99))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)
    scaler = grad_scaler(True)
    crit = CompositeLoss(pixel_mode="l1", l_pix=args.l_pix, l_grad=args.l_grad, l_freq=args.l_freq,
                         l_perc=args.l_perc, freq_cutoff=args.freq_cutoff, variant="sisr",
                         perceptual_variant=getattr(args, "perceptual_variant", "sisr")).to(device)

    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(extract_generator_state(ckpt), strict=True)
        opt.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        if ema is not None:
            if "G_ema" in ckpt:
                ema.load_state_dict(ckpt["G_ema"])
            else:
                ema.sync_from(model)
        start_step = int(ckpt.get("step", 0))
        log(f"Resumed from {args.resume} @ step {start_step}")
    elif args.pretrained:
        inc = model.load_state_dict(extract_generator_state(torch.load(args.pretrained, map_location=device)),
                                    strict=False)
        if ema is not None:
            ema.sync_from(model)
        log(f"Loaded pretrained from {args.pretrained} (strict=False). "
            f"Missing: {len(inc.missing_keys)} Unexpected: {len(inc.unexpected_keys)}")

    model.train()
    step = start_step
    log(f"Total target steps: {args.steps} | starting at step {step}")
    t0 = time.time()
    while step < args.steps:
        for lr_img, hr_img in train_dl:
            step += 1
            lr_img = lr_img.to(device, non_blocking=True)
            hr_img = hr_img.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with train_autocast(True):
                loss = crit(model(lr_img), hr_img)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            stepped = scaler_step_and_update(scaler, opt, scheduler)
            if ema is not None and stepped:
                ema.update(model)

            if step % args.log_every == 0:
                dt = time.time() - t0
                log(f"step {step}/{args.steps} | loss {loss.item():.4f} | lr {scheduler.get_last_lr()[0]:.2e} | "
                    f"{dt / args.log_every:.3f}s/it")
                t0 = time.time()

            if step % args.val_every == 0:
                save_dir = val_dir if step % args.val_save_every == 0 else None
                eval_model = ema.module if ema is not None else model
                v_psnr, v_ssim, _ = validate(eval_model, val_dl, device, save_dir=save_dir, step=step,
                                             scale=args.scale, max_save=args.val_max_save)
                log(format_val("VAL", step, v_psnr, v_ssim))
                ckpt_payload = {
                    "model": model.state_dict(),
                    "arch": model.arch_config(),
                    "optimizer": opt.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "step": step,
                    "val_psnr": v_psnr,
                    "val_ssim": v_ssim,
                    "cfg": {"scale": args.scale, "n_feats": args.n_feats, "n_resblocks": args.n_resblocks,
                            "hr_crop": args.hr_crop, "batch_size": args.batch_size, "total_steps": args.steps},
                }
                if ema is not None:
                    ckpt_payload["G_ema"] = ema.state_dict()
                save_ckpt(ckpt_payload, ckpt_path.replace(".pt", f"_{step}.pt"))

            if step >= args.steps:
                break

    last_payload = {"model": model.state_dict(), "arch": model.arch_config(), "step": step}
    if ema is not None:
        last_payload["G_ema"] = ema.state_dict()
    save_ckpt(last_payload, ckpt_path.replace(".pt", "_last.pt"))
    log("Done.")


if __name__ == "__main__":
    main()
