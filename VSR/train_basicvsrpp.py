"""Standalone BasicVSR++-style trainer for the existing VSR repo.

Deliberately starts without GAN/perceptual losses.  The default recipe follows the
public BasicVSR++ c64n7 REDS setup where practical: 30-frame clips, batch=1,
Charbonnier reconstruction, Adam 1e-4, SPyNet lr_mult=0.25 and SPyNet fixed for
5k iterations.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from datetime import datetime
from typing import Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.utils as vutils

from basicvsrpp_model import (BasicVSRPlusPlusRepo, extract_generator_state,
                                 load_pretrained_flexible)
from basicvsrpp_data import BasicVSRPPClipDataset, BasicVSRPPValDataset
from metrics import psnr, ssim


class TeeLogger:
    def __init__(self, *files):
        self.files = files

    def write(self, data):
        for f in self.files:
            f.write(data)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


def charbonnier(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.sqrt((pred - target).pow(2) + eps * eps).mean()


def rename_old_expfolder(exp_name: str):
    folder = f"checkpoints/{exp_name}"
    if os.path.isdir(folder):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dst = f"{folder}_archived_{stamp}"
        shutil.move(folder, dst)
        print(f"[exp] archived existing {folder} -> {dst}")


def center_crop_pair(lr: torch.Tensor, hr: torch.Tensor, hr_crop: int, scale: int):
    if not hr_crop or hr_crop <= 0:
        return lr, hr
    lr_crop = hr_crop // scale
    h, w = lr.shape[-2:]
    lr_crop = min(lr_crop, h, w)
    y = max(0, (h - lr_crop) // 2)
    x = max(0, (w - lr_crop) // 2)
    lr = lr[..., y:y + lr_crop, x:x + lr_crop]
    hr = hr[..., y * scale:(y + lr_crop) * scale, x * scale:(x + lr_crop) * scale]
    return lr.contiguous(), hr.contiguous()


@torch.no_grad()
def validate(
    model,
    loader,
    device,
    *,
    amp: bool,
    scale: int,
    val_crop: int,
    save_dir: str | None,
    step: int,
    max_save: int,
) -> Tuple[float, float]:
    model.eval()
    p_vals, s_vals = [], []
    for lr, hr, names in loader:
        # DataLoader adds B=1: [1,T,3,H,W]
        lr = lr.to(device, non_blocking=True)
        hr = hr.to(device, non_blocking=True)
        lr, hr = center_crop_pair(lr, hr, val_crop, scale)

        if device.type == "cuda":
            with torch.amp.autocast("cuda", enabled=amp):
                sr = model(lr)
        else:
            sr = model(lr)
        sr = sr.clamp(0, 1)

        for i in range(sr.size(1)):
            p_vals.append(psnr(sr[:, i], hr[:, i]).item())
            s_vals.append(ssim(sr[:, i], hr[:, i]).item())

        if save_dir:
            name = names[0] if isinstance(names, (list, tuple)) else str(names)
            out_dir = os.path.join(save_dir, name)
            os.makedirs(out_dir, exist_ok=True)
            count = min(sr.size(1), max_save)
            for i in range(count):
                base = F.interpolate(lr[:, i], scale_factor=scale, mode="bilinear", align_corners=False) if scale != 1 else lr[:, i]
                row = torch.cat([base.clamp(0, 1), sr[:, i], hr[:, i]], dim=-1)
                vutils.save_image(row, os.path.join(out_dir, f"step{step:07d}_t{i:03d}.png"))

    model.train()
    return (
        sum(p_vals) / max(1, len(p_vals)),
        sum(s_vals) / max(1, len(s_vals)),
    )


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


def main():
    ap = argparse.ArgumentParser()

    # repo/data conventions
    ap.add_argument("--host", type=str, required=True, choices=["local", "colab"])
    ap.add_argument("--data_root", type=str, default="data")
    ap.add_argument("--dataset", type=str, required=True)
    ap.add_argument("--exp_name", type=str, default="basicvsrpp_exp")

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

    args = ap.parse_args()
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

    if args.host == "local":
        train_hr_root = f"{args.data_root}/{args.dataset}/HR"
        train_lr_root = f"{args.data_root}/{args.dataset}/LR"
        val_hr_root = f"{args.data_root}/{args.dataset}/valHR"
        val_lr_root = f"{args.data_root}/{args.dataset}/valLR"
    else:
        train_hr_root = "/content/dataset/HR"
        train_lr_root = "/content/dataset/LR"
        val_hr_root = "/content/dataset/valHR"
        val_lr_root = "/content/dataset/valLR"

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

    model = BasicVSRPlusPlusRepo(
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
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    start_step = 0
    best_psnr = -1e9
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
        best_psnr = float(ckpt.get("val_psnr", -1e9))
        print(f"[resume] step {start_step}")

    if not args.resume:
        rename_old_expfolder(args.exp_name)
    ckpt_dir = f"checkpoints/{args.exp_name}"
    os.makedirs(ckpt_dir, exist_ok=True)
    log_path = os.path.join(ckpt_dir, "training_log.txt")
    log_file = open(log_path, "a", buffering=1)
    sys.stdout = TeeLogger(sys.stdout, log_file)
    sys.stderr = TeeLogger(sys.stderr, log_file)

    print(f"[log] saving training output to {log_path}")
    print("[args] command:", " ".join(sys.argv))
    print("[args] resolved configuration:")
    for k, v in sorted(vars(args).items()):
        print(f"[args]   {k} = {v!r}")
    print("[args] end configuration")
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
            v_psnr, v_ssim = validate(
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
            best_psnr = max(best_psnr, v_psnr)
            ckpt_path = os.path.join(ckpt_dir, f"basicvsrpp_ckpt_step{step:07d}.pt")
            torch.save(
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

    torch.save(
        {"model": model.state_dict(), "arch": model.arch_config(), "args": vars(args)},
        os.path.join(ckpt_dir, "basicvsrpp_G_final.pt"),
    )
    print("[done] training complete")


if __name__ == "__main__":
    main()
