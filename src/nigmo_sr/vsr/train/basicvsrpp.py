"""BasicVSR++ training (Charbonnier + optional HR-only degradation, perceptual, and PatchGAN).

    nigmo-train-vsr basicvsrpp --config configs/vsr/basicvsrpp_x2.yaml --exp_name X --dataset Y
"""
import contextlib
import os
import shutil
import time

import torch
from torch.utils.data import DataLoader

from ...common.checkpoint import extract_generator_state, save_ckpt, save_generator
from ...common.config import parse_with_config
from ...common.experiment import start_experiment
from ...common.paths import dataset_dirs
from ...common.runtime import grad_scaler, scaler_step_and_update
from ...common.train_utils import ModelEMA, ramp, set_requires_grad
from ...discriminators import build_discriminator
from ...losses import CompositeLoss, charbonnier, d_hinge, feature_matching, g_hinge
from ..archs.basicvsrpp import BasicVSRPP, load_pretrained_flexible
from ..data import (
    BasicVSRPPClipDataset,
    BasicVSRPPValDataset,
    HROnlyBasicVSRPPClipDataset,
    HROnlyBasicVSRPPValDataset,
)
from ..degradation import load_training_presets, training_presets_path
from .args import build_basicvsrpp_parser as build_parser
from .validate import validate_clips


def load_pretrained_model(model, path: str, device):
    obj = torch.load(path, map_location="cpu")
    inc, info = load_pretrained_flexible(model, obj)
    src_arch = info["source_arch"]
    print(
        f"[pretrained] loaded {path} | source_mode={info['source_mode']} "
        f"source_scale={info['source_scale']} | tensors={info['loaded_tensors']}/"
        f"{info['source_tensors']} | parameter_coverage={100*info['loaded_fraction']:.1f}% | "
        f"missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}"
    )
    if src_arch:
        print(f"[pretrained] source arch={src_arch}")
    if inc.missing_keys:
        print(f"[pretrained] newly initialized / unmapped (first 16): {inc.missing_keys[:16]}")
    if inc.unexpected_keys:
        print(f"[pretrained] first unexpected: {inc.unexpected_keys[:12]}")
    model.to(device)


def main(argv=None):
    ap = build_parser()
    args = parse_with_config(ap, argv)
    if args.hr_crop % args.scale != 0:
        raise ValueError("--hr_crop must be divisible by --scale")
    if args.degrade_preset and args.degrade_preset not in load_training_presets():
        ap.error(f"--degrade_preset {args.degrade_preset!r} is not in vsr/degradation/presets/training.py")

    prop_down = 1 if args.propagation_mode == "native" else 4 // args.scale
    lr_crop = args.hr_crop // args.scale
    if lr_crop % prop_down != 0:
        raise ValueError(
            f"LR crop {lr_crop} must be divisible by propagation downsample {prop_down}"
        )
    if lr_crop // prop_down < 64:
        raise ValueError(
            f"Propagation crop would be {lr_crop // prop_down}px; BasicVSR++ SPyNet "
            "path requires at least 64px. Increase --hr_crop."
        )
    if args.val_crop and args.val_crop > 0:
        if args.val_crop % args.scale != 0:
            raise ValueError("--val_crop must be divisible by --scale")
        val_lr = args.val_crop // args.scale
        if val_lr // prop_down < 64:
            raise ValueError(
                f"--val_crop gives only {val_lr // prop_down}px propagation resolution; "
                "use at least 256 for output_quarter."
            )

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dirs = dataset_dirs(args.host, args.data_root, args.dataset, args.colab_root)
    train_hr_root, train_lr_root, val_hr_root, val_lr_root = dirs.hr, dirs.lr, dirs.val_hr, dirs.val_lr

    val_dl_degraded = None
    if args.hr_only:
        train_ds = HROnlyBasicVSRPPClipDataset(
            train_hr_root,
            scale=args.scale,
            hr_crop=args.hr_crop,
            num_frames=args.T,
            interval=args.interval,
            hflip=not args.no_hflip,
            vflip=not args.no_vflip,
            transpose=not args.no_transpose,
            temporal_reverse=not args.no_temporal_reverse,
            lr_degrade_prob=args.lr_degrade_prob,
            degrade_pad_hr=args.degrade_pad_hr,
            preset_name=args.degrade_preset,
        )
        val_kw = dict(
            scale=args.scale,
            seq_len=args.val_seq_len,
            val_crop=args.val_crop,
            seed=args.val_degrade_seed,
            preset_name=args.degrade_preset,
            degrade_pad_hr=args.degrade_pad_hr,
        )
        val_ds = HROnlyBasicVSRPPValDataset(val_hr_root, degrade=False, **val_kw)
        if args.val_degrade_prob > 0:
            val_dl_degraded = DataLoader(
                HROnlyBasicVSRPPValDataset(val_hr_root, degrade=True, **val_kw),
                batch_size=1,
                shuffle=False,
                num_workers=1,
                pin_memory=True,
            )
    else:
        train_ds = BasicVSRPPClipDataset(
            train_lr_root,
            train_hr_root,
            scale=args.scale,
            hr_crop=args.hr_crop,
            num_frames=args.T,
            interval=args.interval,
            hflip=not args.no_hflip,
            vflip=not args.no_vflip,
            transpose=not args.no_transpose,
            temporal_reverse=not args.no_temporal_reverse,
        )
        val_ds = BasicVSRPPValDataset(val_lr_root, val_hr_root, seq_len=args.val_seq_len)

    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.hr_only and args.num_workers > 0,
    )
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=1, pin_memory=True)

    model = BasicVSRPP(
        scale=args.scale,
        mid_channels=args.mid_channels,
        num_blocks=args.num_blocks,
        feat_blocks=args.feat_blocks,
        reconstruction_blocks=args.reconstruction_blocks,
        deform_groups=args.deform_groups,
        max_residue_magnitude=args.max_residue_magnitude,
        propagation_mode=args.propagation_mode,
    ).to(device)

    # Load generator/SPyNet before optimizer creation.
    if args.resume:
        pass  # exact model state is loaded below
    elif args.pretrained:
        load_pretrained_model(model, args.pretrained, device)
    elif args.spynet_weights.lower() not in ("none", "off", ""):
        model.spynet.load_pretrained(args.spynet_weights, map_location="cpu")
        model.to(device)
    else:
        print("[spynet] WARNING: training SPyNet from scratch; this differs from the standard BasicVSR++ recipe.")

    ema = ModelEMA(model, decay=args.ema_decay) if getattr(args, "ema_decay", 0.0) > 0 else None

    spynet_params = list(model.spynet.parameters())
    spynet_ids = {id(p) for p in spynet_params}
    main_params = [p for p in model.parameters() if id(p) not in spynet_ids]
    optimizer = torch.optim.Adam(
        [
            {"params": main_params, "lr": args.lr, "name": "main"},
            {"params": spynet_params, "lr": args.lr * args.spynet_lr_mult, "name": "spynet"},
        ],
        betas=(0.9, 0.99),
        weight_decay=args.wd,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.steps,
        eta_min=args.eta_min,
    )
    scaler = grad_scaler(args.amp and device.type == "cuda")

    use_extra_rec = (args.l_grad > 0) or (args.l_freq > 0) or (args.l_perc > 0)
    extra_rec_loss = (
        CompositeLoss(
            l_pix=0.0,
            l_grad=args.l_grad,
            l_freq=args.l_freq,
            l_perc=args.l_perc,
            freq_cutoff=args.freq_cutoff,
            variant="vsr",
        ).to(device)
        if use_extra_rec
        else None
    )

    use_gan = args.adv_weight > 0
    D = opt_D = sched_D = scaler_D = None
    if use_gan:
        D = build_discriminator(getattr(args, "D_type", "patch"), in_ch=3, base=args.D_base,
                                n_layers=args.D_layers, spectral=True).to(device)
        opt_D = torch.optim.AdamW(D.parameters(), lr=args.lr_D, weight_decay=0.0, betas=(0.9, 0.99))
        sched_D = torch.optim.lr_scheduler.CosineAnnealingLR(opt_D, T_max=args.steps, eta_min=args.eta_min)
        scaler_D = grad_scaler(args.amp and device.type == "cuda")

    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        resume_arch = ckpt.get("arch", {}) if isinstance(ckpt, dict) else {}
        resume_mode = resume_arch.get("propagation_mode", "native")
        resume_scale = int(resume_arch.get("scale", args.scale))
        if resume_mode != args.propagation_mode or resume_scale != args.scale:
            raise RuntimeError(
                "--resume requires the exact same architecture. Checkpoint is "
                f"scale={resume_scale}, propagation_mode={resume_mode!r}; requested "
                f"scale={args.scale}, propagation_mode={args.propagation_mode!r}. "
                "Use --pretrained instead for cross-mode/cross-head transfer."
            )
        model.load_state_dict(extract_generator_state(ckpt), strict=True)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        if use_gan and "D" in ckpt:
            D.load_state_dict(ckpt["D"])
            if "opt_D" in ckpt:
                opt_D.load_state_dict(ckpt["opt_D"])
            if "sched_D" in ckpt:
                sched_D.load_state_dict(ckpt["sched_D"])
            if "scaler_D" in ckpt:
                scaler_D.load_state_dict(ckpt["scaler_D"])
        if ema is not None:
            if "G_ema" in ckpt:
                ema.load_state_dict(ckpt["G_ema"])
            else:
                ema.sync_from(model)
        start_step = int(ckpt.get("step", 0))
        print(f"[resume] step {start_step}")

    # Archives an existing run folder only for fresh runs (not --resume).
    ckpt_dir = start_experiment(args, log_name="training_log.txt")
    if args.hr_only:
        shutil.copy(training_presets_path(), os.path.join(ckpt_dir, "video_degrade_presets.py"))
        print(
            f"[hr-only] preset={args.degrade_preset or 'random per clip'} | "
            f"degrade p={args.lr_degrade_prob:g} | pad={args.degrade_pad_hr}"
        )
    print(f"[data] train clips={len(train_ds)} | val sequences={len(val_ds)} | iters/epoch={len(train_dl)}")
    print(f"[model] parameters={sum(p.numel() for p in model.parameters())/1e6:.3f}M | arch={model.arch_config()}")

    # Match official fix_iter behavior: SPyNet frozen at the beginning.
    spynet_frozen = None

    def update_spynet_freeze(step: int):
        nonlocal spynet_frozen
        should_freeze = step <= args.fix_spynet
        if should_freeze != spynet_frozen:
            for p in model.spynet.parameters():
                p.requires_grad_(not should_freeze)
            spynet_frozen = should_freeze
            print(f"[spynet] step {step}: {'FROZEN' if should_freeze else 'trainable'}")

    model.train()
    if D is not None:
        D.train()
    train_iter = iter(train_dl)
    epoch = 1
    t0 = time.time()

    for step in range(start_step + 1, args.steps + 1):
        update_spynet_freeze(step)
        try:
            lr, hr, _, _ = next(train_iter)
        except StopIteration:
            epoch += 1
            train_iter = iter(train_dl)
            lr, hr, _, _ = next(train_iter)

        lr = lr.to(device, non_blocking=True)
        hr = hr.to(device, non_blocking=True)

        def _amp():
            return torch.amp.autocast("cuda", enabled=args.amp) if device.type == "cuda" else contextlib.nullcontext()

        with _amp():
            sr = model(lr)

        loss_d_val = 0.0
        if use_gan:
            sr_flat_det = sr.detach().reshape(-1, *sr.shape[2:])
            hr_flat = hr.reshape(-1, *hr.shape[2:])
            set_requires_grad(D, True)
            opt_D.zero_grad(set_to_none=True)
            with _amp():
                real_logits = D(hr_flat)
                fake_logits = D(sr_flat_det)
                loss_D = d_hinge(real_logits, fake_logits)
            scaler_D.scale(loss_D).backward()
            scaler_D.unscale_(opt_D)
            if args.grad_clip and args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(D.parameters(), args.grad_clip)
            scaler_step_and_update(scaler_D, opt_D, sched_D)
            loss_d_val = float(loss_D.item())
            set_requires_grad(D, False)

        optimizer.zero_grad(set_to_none=True)
        with _amp():
            charb_val = charbonnier(sr, hr, eps=args.charb_eps)
            loss = args.l_pix * charb_val
            if extra_rec_loss is not None:
                sr_flat = sr.reshape(-1, *sr.shape[2:])
                hr_flat = hr.reshape(-1, *hr.shape[2:])
                loss = loss + extra_rec_loss(sr_flat, hr_flat)
            if use_gan:
                sr_flat = sr.reshape(-1, *sr.shape[2:])
                hr_flat = hr.reshape(-1, *hr.shape[2:])
                fake_logits, fake_feats = D(sr_flat, return_feats=True)
                adv_w = ramp(args.adv_weight, step, args.adv_warmup)
                loss = loss + adv_w * g_hinge(fake_logits)
                if args.fm_weight > 0:
                    with torch.no_grad():
                        _, real_feats = D(hr_flat, return_feats=True)
                    loss = loss + args.fm_weight * feature_matching(real_feats, fake_feats)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if args.grad_clip and args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        stepped = scaler_step_and_update(scaler, optimizer, scheduler)
        if ema is not None and stepped:
            ema.update(model)

        if step % args.print_every == 0:
            dt = time.time() - t0
            lr_main = scheduler.get_last_lr()[0]
            lr_spy = scheduler.get_last_lr()[1]
            iter_in_epoch = ((step - 1) % max(1, len(train_dl))) + 1
            extra_msg = f" | total {loss.item():.4f}" if (use_extra_rec or use_gan) else ""
            gan_msg = f" | D {loss_d_val:.4f}" if use_gan else ""
            print(
                f"[{step:7d}/{args.steps}] | epoch {epoch:04d} "
                f"({iter_in_epoch:05d}/{len(train_dl):05d}) | "
                f"charb {charb_val.item():.6f}{extra_msg}{gan_msg} | lr {lr_main:.2e} spyLR {lr_spy:.2e} | "
                f"{dt/args.print_every:.3f}s/it"
            )
            t0 = time.time()

        if step % args.val_every == 0:
            save_dir = None
            if step % args.val_save_every == 0:
                save_dir = os.path.join(ckpt_dir, "val_vis_basicvsrpp")
            eval_model = ema.module if ema is not None else model
            v_psnr, v_ssim = validate_clips(
                eval_model,
                val_dl,
                device,
                amp=args.amp,
                scale=args.scale,
                val_crop=args.val_crop,
                save_dir=None if val_dl_degraded is not None else save_dir,
                step=step,
                max_save=args.val_max_save,
            )
            print(f"[VAL{'/clean' if args.hr_only else ''}] step {step} | PSNR {v_psnr:.2f} dB | SSIM {v_ssim:.4f}")
            if val_dl_degraded is not None:
                d_psnr, d_ssim = validate_clips(
                    eval_model,
                    val_dl_degraded,
                    device,
                    amp=args.amp,
                    scale=args.scale,
                    val_crop=args.val_crop,
                    save_dir=save_dir,
                    step=step,
                    max_save=args.val_max_save,
                )
                print(f"[VAL/degraded] step {step} | PSNR {d_psnr:.2f} dB | SSIM {d_ssim:.4f}")
            ckpt_path = os.path.join(ckpt_dir, f"basicvsrpp_ckpt_step{step:07d}.pt")
            payload = {
                "G": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "step": step,
                "val_psnr": v_psnr,
                "val_ssim": v_ssim,
                "arch": model.arch_config(),
                "args": vars(args),
            }
            if ema is not None:
                payload["G_ema"] = ema.state_dict()
            if use_gan:
                payload.update({
                    "D": D.state_dict(),
                    "opt_D": opt_D.state_dict(),
                    "sched_D": sched_D.state_dict(),
                    "scaler_D": scaler_D.state_dict(),
                })
            save_ckpt(payload, ckpt_path)

    save_generator(model, os.path.join(ckpt_dir, "basicvsrpp_G_final.pt"), args=vars(args))
    if ema is not None:
        save_generator(ema.module, os.path.join(ckpt_dir, "basicvsrpp_G_ema_final.pt"), args=vars(args))
    print("[done] training complete")


if __name__ == "__main__":
    main()
