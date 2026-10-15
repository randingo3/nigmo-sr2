"""BasicVSR++ training (Charbonnier loss, SPyNet warm-up freeze, cosine LR).

    nigmo-train-vsr basicvsrpp --config configs/vsr/basicvsrpp_x2.yaml --exp_name X --dataset Y
"""
import argparse
import os
import time

import torch
from torch.utils.data import DataLoader

from ...common.checkpoint import extract_generator_state, save_ckpt, save_generator
from ...common.config import add_config_arg, parse_with_config
from ...common.experiment import start_experiment
from ...common.paths import add_data_location_args, dataset_dirs
from ...common.runtime import grad_scaler
from ...losses import charbonnier
from ..archs.basicvsrpp import BasicVSRPP, load_pretrained_flexible
from ..data import BasicVSRPPClipDataset, BasicVSRPPValDataset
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


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    add_config_arg(ap)

    # repo/data conventions
    add_data_location_args(ap)
    ap.add_argument("--exp_name", "--expname", dest="exp_name", type=str, default="basicvsrpp_exp")
    ap.add_argument("--out_root", type=str, default="checkpoints")

    # architecture: official c64n7-ish defaults
    ap.add_argument("--scale", type=int, default=2, choices=[1, 2, 4])
    ap.add_argument("--mid_channels", type=int, default=64)
    ap.add_argument("--num_blocks", type=int, default=7, help="Residual blocks in EACH of the four propagation branches")
    ap.add_argument("--feat_blocks", type=int, default=5)
    ap.add_argument("--reconstruction_blocks", type=int, default=5)
    ap.add_argument("--deform_groups", type=int, default=16)
    ap.add_argument("--max_residue_magnitude", type=float, default=10.0)
    ap.add_argument(
        "--propagation_mode",
        choices=["native", "output_quarter"],
        default="native",
        help=("native: temporal grid at LR/input resolution; output_quarter: "
              "temporal grid at one-quarter final output resolution"),
    )

    # clips / augmentation
    ap.add_argument("--T", type=int, default=30, help="Training clip length; official REDS BasicVSR++ uses 30")
    ap.add_argument("--interval", type=int, default=1)
    ap.add_argument("--hr_crop", type=int, default=256)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--no_hflip", action="store_true")
    ap.add_argument("--no_vflip", action="store_true")
    ap.add_argument("--no_transpose", action="store_true")
    ap.add_argument("--no_temporal_reverse", action="store_true")

    # training recipe
    ap.add_argument("--steps", type=int, default=600000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--spynet_lr_mult", type=float, default=0.25)
    ap.add_argument("--fix_spynet", type=int, default=5000)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--charb_eps", type=float, default=1e-6)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--grad_clip", type=float, default=0.0, help="0 disables clipping")
    ap.add_argument("--eta_min", type=float, default=1e-7)

    # pretrained/resume
    ap.add_argument(
        "--spynet_weights",
        type=str,
        default="auto",
        help="'auto' downloads official BasicVSR SPyNet; 'none' trains it from scratch; or give local path",
    )
    ap.add_argument("--pretrained", type=str, default=None, help="Repo-native BasicVSR++ generator/checkpoint")
    ap.add_argument("--resume", type=str, default=None)

    # logging / validation
    ap.add_argument("--print_every", type=int, default=100)
    ap.add_argument("--val_every", type=int, default=500)
    ap.add_argument("--val_save_every", type=int, default=500)
    ap.add_argument("--val_crop", type=int, default=256)
    ap.add_argument("--val_seq_len", type=int, default=None)
    ap.add_argument("--val_max_save", type=int, default=30)

    return ap


def main(argv=None):
    ap = build_parser()
    args = parse_with_config(ap, argv)
    if args.hr_crop % args.scale != 0:
        raise ValueError("--hr_crop must be divisible by --scale")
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
        start_step = int(ckpt.get("step", 0))
        print(f"[resume] step {start_step}")

    # Archives an existing run folder only for fresh runs (not --resume).
    ckpt_dir = start_experiment(args, log_name="training_log.txt")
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

        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            with torch.amp.autocast("cuda", enabled=args.amp):
                sr = model(lr)
                loss = charbonnier(sr, hr, eps=args.charb_eps)
        else:
            sr = model(lr)
            loss = charbonnier(sr, hr, eps=args.charb_eps)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if args.grad_clip and args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if step % args.print_every == 0:
            dt = time.time() - t0
            lr_main = scheduler.get_last_lr()[0]
            lr_spy = scheduler.get_last_lr()[1]
            iter_in_epoch = ((step - 1) % max(1, len(train_dl))) + 1
            print(
                f"[{step:7d}/{args.steps}] | epoch {epoch:04d} "
                f"({iter_in_epoch:05d}/{len(train_dl):05d}) | "
                f"charb {loss.item():.6f} | lr {lr_main:.2e} spyLR {lr_spy:.2e} | "
                f"{dt/args.print_every:.3f}s/it"
            )
            t0 = time.time()

        if step % args.val_every == 0:
            save_dir = None
            if step % args.val_save_every == 0:
                save_dir = os.path.join(ckpt_dir, "val_vis_basicvsrpp")
            v_psnr, v_ssim = validate_clips(
                model,
                val_dl,
                device,
                amp=args.amp,
                scale=args.scale,
                val_crop=args.val_crop,
                save_dir=save_dir,
                step=step,
                max_save=args.val_max_save,
            )
            print(f"[VAL] step {step} | PSNR {v_psnr:.2f} dB | SSIM {v_ssim:.4f}")
            ckpt_path = os.path.join(ckpt_dir, f"basicvsrpp_ckpt_step{step:07d}.pt")
            save_ckpt(
                {
                    "G": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "step": step,
                    "val_psnr": v_psnr,
                    "val_ssim": v_ssim,
                    "arch": model.arch_config(),
                    "args": vars(args),
                },
                ckpt_path,
            )

    save_generator(model, os.path.join(ckpt_dir, "basicvsrpp_G_final.pt"), args=vars(args))
    print("[done] training complete")


if __name__ == "__main__":
    main()
