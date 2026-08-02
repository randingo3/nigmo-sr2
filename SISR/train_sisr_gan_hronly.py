\
# train_sisr_gan_hronly.py
import os, time, argparse, shutil, logging
from datetime import datetime

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sisr_model import EDSRLite, make_generator
from sisr_losses import CompositeLoss
from sisr_discriminator import PatchDiscriminator
from gan_losses import d_hinge, g_hinge, feature_matching
from sisr_data_unpaired import UnpairedSISRDataset  # updated with degrade_pad_hr
from metrics import psnr, ssim
from lpips_metric import LPIPSWrapper  # optional; use --lpips

def _save_grid(t: torch.Tensor, path: str, nrow: int = 8):
    """Minimal replacement for torchvision.utils.save_image for NCHW or CHW tensors in [0,1]."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if t.dim() == 3:
        t = t.unsqueeze(0)
    t = t.detach().cpu().clamp(0, 1)
    n, c, h, w = t.shape
    nrow = max(1, int(nrow))
    nrow = min(nrow, n)  # avoid large empty black padding when n < nrow
    ncol = (n + nrow - 1) // nrow
    canvas = np.zeros((ncol * h, nrow * w, c), dtype=np.uint8)
    for idx in range(n):
        r = idx // nrow
        col = idx % nrow
        img = (t[idx].permute(1,2,0).numpy() * 255.0 + 0.5).astype(np.uint8)
        canvas[r*h:(r+1)*h, col*w:(col+1)*w, :] = img
    Image.fromarray(canvas, mode='RGB').save(path)




def setup_logger(log_path: str) -> logging.Logger:
    """Log to both console and a file under checkpoints/<expname>."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger = logging.getLogger("sisr_gan")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Avoid duplicate handlers if main() is called twice in notebooks.
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        fh = logging.FileHandler(log_path)
        fh.setFormatter(fmt)
        logger.addHandler(sh)
        logger.addHandler(fh)
    return logger


def _save_lr_aug_batch(lr, out_dir, step, *, max_save=8, nrow=4, upscale_to=None):
    """Save a grid of LR (and optionally bicubic-upscaled LR) for degradation debugging."""
    os.makedirs(out_dir, exist_ok=True)
    B = min(lr.size(0), max_save)
    lr_small = lr[:B].detach().cpu().clamp(0, 1)
    _save_grid(lr_small, os.path.join(out_dir, f"lr_step{step:06d}.png"), nrow=nrow)
    if upscale_to is not None:
        lr_up = F.interpolate(lr_small, size=upscale_to, mode="bicubic", align_corners=False)
        _save_grid(lr_up, os.path.join(out_dir, f"lr_up_step{step:06d}.png"), nrow=nrow)


def _save_triplets(lr, sr, hr, out_dir, step, scale, max_save=16):
    os.makedirs(out_dir, exist_ok=True)
    B = min(lr.size(0), max_save)
    for i in range(B):
        if scale == 1:
            lr_up = lr[i:i+1]
        else:
            lr_up = F.interpolate(lr[i:i+1], size=hr.shape[-2:], mode="bicubic", align_corners=False)
        row = torch.cat([lr_up, sr[i:i+1].clamp(0,1), hr[i:i+1]], dim=-1)
        _save_grid(row, os.path.join(out_dir, f"step{step:06d}_idx{i}.png"))


def validate(model, val_loader, device, *, save_dir=None, step=None, scale=2, max_save=16, lpips_metric=None):
    model.eval()
    p_list, s_list, l_list = [], [], []
    with torch.no_grad():
        for lr, hr in val_loader:
            lr, hr = lr.to(device), hr.to(device)
            sr = model(lr).clamp(0,1)
            p_list.append(psnr(sr, hr).item())
            s_list.append(ssim(sr, hr).item())
            if lpips_metric is not None:
                l_list += lpips_metric(sr, hr).tolist()
            if (save_dir is not None) and (step is not None):
                _save_triplets(lr, sr, hr, save_dir, step, scale, max_save)
                save_dir = None  # only first batch
    model.train()
    psnr_avg = sum(p_list)/len(p_list)
    ssim_avg = sum(s_list)/len(s_list)
    lpips_avg = (sum(l_list)/len(l_list)) if l_list else None
    return psnr_avg, ssim_avg, lpips_avg


def save_ckpt(state, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def ramp(weight, step, warmup):
    if warmup <= 0:
        return weight
    return weight * min(1.0, step / float(warmup))


def rename_old_expfolder(exp_name):
    """
    If checkpoints/<exp_name> already exists, rename it aside (archive) so a fresh run
    doesn't mix with old checkpoints.
    """
    folder_name = f"checkpoints/{exp_name}"
    if os.path.isdir(folder_name):
        print(folder_name + " detected as existing folder")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        archived_name = f"{folder_name}_archived_{timestamp}"
        shutil.move(folder_name, archived_name)
        print(folder_name + " has been renamed to " + archived_name)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", type=str, required=True, default="local", choices=["local", "colab"], help="colab or local")
    ap.add_argument("--data_root", type=str, default="data")
    ap.add_argument("--expname", type=str, required=True, help="experiment name")
    ap.add_argument("--dataset", type=str, required=True, help="dataset name under data/, e.g., datasetname")
    ap.add_argument("--scale", type=int, default=2, choices=[1,2,4])
    ap.add_argument("--hr_crop", type=int, default=256)
    ap.add_argument("--crop_mode", type=str, default="random", choices=["random","center"])
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--log_every", type=int, default=100, help="print/log every N steps")

    # generator arch
    ap.add_argument("--arch", type=str, default="blindsr_unet", choices=["edsr","blindsr_unet"])
    ap.add_argument("--model_preset", type=str, default="large", choices=["tiny","small","large","xl"])
    ap.add_argument("--n_feats", type=int, default=64)
    ap.add_argument("--n_resblocks", type=int, default=115)
    ap.add_argument("--kernelsize", type=int, default=3)

    # conditioned U-Net overrides (optional)
    ap.add_argument("--base_ch", type=int, default=0, help="override preset base channels for blindsr_unet")
    ap.add_argument("--bottleneck_depth", type=int, default=0, help="override preset bottleneck depth")
    ap.add_argument("--cond_dim", type=int, default=0, help="override preset degradation embedding dim")
    ap.add_argument("--attn_heads", type=int, default=0, help="override preset bottleneck attention heads")
    ap.add_argument("--attn_window", type=int, default=0, help="override preset bottleneck attention window size")
    ap.add_argument("--attn_every", type=int, default=0, help="insert attention every N bottleneck blocks")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--expansion", type=float, default=2.0)
    ap.add_argument("--dw_kernel_size", type=int, default=5)
    ap.add_argument("--upsample_mode", type=str, default="pixelshuffle", choices=["pixelshuffle","interp"])

    # opt
    ap.add_argument("--lr_G", type=float, default=1e-4)
    ap.add_argument("--lr_D", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)

    # reconstruction loss
    ap.add_argument("--l_pix", type=float, default=0.5)
    ap.add_argument("--l_grad", type=float, default=0.05)
    ap.add_argument("--l_freq", type=float, default=0.05)
    ap.add_argument("--l_perc", type=float, default=0.10)
    ap.add_argument("--freq_cutoff", type=float, default=0.20)

    # GAN
    ap.add_argument("--adv_weight", type=float, default=1e-3)
    ap.add_argument("--fm_weight", type=float, default=10.0)
    ap.add_argument("--adv_warmup", type=int, default=3000)
    ap.add_argument("--D_base", type=int, default=64)
    ap.add_argument("--D_layers", type=int, default=4)

    # --- HR-only dataset knobs ---
    ap.add_argument("--lr_degrade_prob", type=float, default=1.0,
                    help="probability to apply random LR degradation (else clean bicubic downsample)")
    ap.add_argument("--color_jitter_prob", type=float, default=0.3)

    ap.add_argument("--degrade_pad_hr", type=int, default=0,
                help="reflect-pad HR crop by this many pixels on each side before degradation, then crop back after (reduces edge artifacts). Recommended: 8-16 for 256 crops.")

# --- debug: save degraded LR batches ---
    ap.add_argument("--save_lr_augs", action="store_true",
                    help="save some augmented LR tiles to disk for debugging")
    ap.add_argument("--lr_aug_save_every_ckpts", type=int, default=1,
                    help="save LR-aug samples every N checkpoints (validation+save events)")
    ap.add_argument("--lr_aug_max_save", type=int, default=8,
                    help="max tiles to save from a batch")
    ap.add_argument("--lr_aug_nrow", type=int, default=4,
                    help="grid nrow for saved LR tiles")

    # pretrained / resume
    ap.add_argument("--pretrained", type=str, default=None, help="generator weights only")
    ap.add_argument("--resume", type=str, default=None, help="resume full GAN training (G+D)")

    # validation viz
    ap.add_argument("--val_save_dir", type=str, default="val_vis_gan")
    ap.add_argument("--val_save_every", type=int, default=1000)
    ap.add_argument("--val_max_save", type=int, default=16)

    # validation degradation (optional second validation track)
    ap.add_argument("--val_degrade_prob", type=float, default=1.0,
                    help="if >0, run an additional validation on degraded LR synthesized from valHR")
    ap.add_argument("--val_degrade_seed", type=int, default=1234,
                    help="seed for deterministic degraded validation (seed + index)")

    # LPIPS reporting
    ap.add_argument("--lpips", action="store_true")
    ap.add_argument("--lpips_net", type=str, default="vgg", choices=["vgg","alex","squeeze"])
    return ap.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Start fresh unless resuming (do this BEFORE creating log/checkpoint dirs)
    if not args.resume:
        rename_old_expfolder(args.expname)

    exp_dir = f"checkpoints/{args.expname}"
    ckpt_path = f"{exp_dir}/sisr_gan_{args.arch}_x{args.scale}.pt"
    args.val_save_dir = f"{exp_dir}/val_vis_gan"
    os.makedirs(exp_dir, exist_ok=True)
    logger = setup_logger(f"{exp_dir}/train.log")
    logger.info(f"Experiment: {args.expname} | dataset: {args.dataset} | device: {device}")
    logger.info("Args: " + " ".join([f"{k}={v}" for k, v in sorted(vars(args).items())]))
    #copy current deg-presets
    shutil.copy("degrade_presets.py", os.path.join(exp_dir, "degrade_presets.py"))

    # -------------------
    # Data (HR-only tiles)
    # -------------------
    if args.host=="local":
            hr_dir=f"{args.data_root}/{args.dataset}/HR"
            valhr_dir=f"{args.data_root}/{args.dataset}/valHR"
    else:
        hr_dir=f"/content/dataset/HR"
        valhr_dir=f"/content/dataset/valHR"

    train_ds = UnpairedSISRDataset(
        hr_dir=hr_dir,
        hr_crop_size=args.hr_crop,
        scale=args.scale,
        crop_mode=args.crop_mode,
        # shared geometric
        hflip_prob=0.5, vflip_prob=0.0, rot90_prob=0.0,
        # shared color aug (applies to BOTH HR and LR)
        color_jitter_prob=args.color_jitter_prob,
        cj_brightness=0.1, cj_contrast=0.1, cj_saturation=0.1, cj_hue=0.02,
        # LR-only random degrade
        lr_degrade_prob=args.lr_degrade_prob,
        degrade_pad_hr=int(args.degrade_pad_hr),
    )

    # Validation:
    #  - always run a clean-LR validation (stable SR quality tracking)
    #  - optionally run a *degraded-LR* validation (robustness tracking), made deterministic via seed+index
    val_ds_clean = UnpairedSISRDataset(
        hr_dir=valhr_dir,
        hr_crop_size=args.hr_crop,
        scale=args.scale,
        crop_mode="center",
        hflip_prob=0.0, vflip_prob=0.0, rot90_prob=0.0,
        color_jitter_prob=0.0,
        lr_degrade_prob=0.0,
        degrade_pad_hr=int(args.degrade_pad_hr),
    )

    val_ds_deg = None
    if args.val_degrade_prob and args.val_degrade_prob > 0:
        val_ds_deg = UnpairedSISRDataset(
            hr_dir=f"{args.data_root}/{args.dataset}/valHR",
            hr_crop_size=args.hr_crop,
            scale=args.scale,
            crop_mode="center",
            hflip_prob=0.0, vflip_prob=0.0, rot90_prob=0.0,
            color_jitter_prob=0.0,
            lr_degrade_prob=float(args.val_degrade_prob),
            deterministic_degrade_seed=int(args.val_degrade_seed),
            degrade_pad_hr=int(args.degrade_pad_hr),
        )

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=8, pin_memory=True, drop_last=True)
    val_dl_clean = DataLoader(val_ds_clean, batch_size=8, shuffle=False,
                        num_workers=0, pin_memory=True)
    val_dl_deg = None
    if val_ds_deg is not None:
        val_dl_deg = DataLoader(val_ds_deg, batch_size=8, shuffle=False,
                        num_workers=0, pin_memory=True)

    # -------------------
    # Models
    # -------------------
    G = make_generator(args).to(device)
    D = PatchDiscriminator(in_ch=3, base=args.D_base, n_layers=args.D_layers, spectral=True).to(device)

    scaler_G = torch.cuda.amp.GradScaler(enabled=True)
    scaler_D = torch.cuda.amp.GradScaler(enabled=True)

    opt_G = torch.optim.AdamW(G.parameters(), lr=args.lr_G, weight_decay=args.wd, betas=(0.9, 0.99))
    opt_D = torch.optim.AdamW(D.parameters(), lr=args.lr_D, weight_decay=0.0, betas=(0.9, 0.99))
    sched_G = torch.optim.lr_scheduler.CosineAnnealingLR(opt_G, T_max=args.steps, eta_min=args.lr_G*0.1)
    sched_D = torch.optim.lr_scheduler.CosineAnnealingLR(opt_D, T_max=args.steps, eta_min=args.lr_D*0.1)

    # load pretrained / resume
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        G.load_state_dict(ckpt["G"])
        D.load_state_dict(ckpt["D"])
        opt_G.load_state_dict(ckpt["opt_G"])
        opt_D.load_state_dict(ckpt["opt_D"])
        sched_G.load_state_dict(ckpt["sched_G"])
        sched_D.load_state_dict(ckpt["sched_D"])
        if "scaler_G" in ckpt:
            scaler_G.load_state_dict(ckpt["scaler_G"])
        if "scaler_D" in ckpt:
            scaler_D.load_state_dict(ckpt["scaler_D"])
        start_step = int(ckpt.get("step", 0))
        logger.info(f"Resumed @ step {start_step}")
    else:
        start_step = 0
        if args.pretrained:
            pt = torch.load(args.pretrained, map_location=device)

            # 1) full GAN checkpoint from this script
            if isinstance(pt, dict) and "G" in pt:
                state = pt["G"]

            # 2) other common wrappers
            elif isinstance(pt, dict) and "model" in pt:
                state = pt["model"]
            elif isinstance(pt, dict) and "state_dict" in pt:
                state = pt["state_dict"]

            # 3) already a raw state_dict
            else:
                state = pt

            # Handle DataParallel "module." prefix if needed
            if isinstance(state, dict) and any(k.startswith("module.") for k in state.keys()):
                state = {k.replace("module.", "", 1): v for k, v in state.items()}

            G.load_state_dict(state, strict=True)
            logger.info(f"Loaded pretrained G from {args.pretrained}")

    # losses
    rec_loss = CompositeLoss(
        pixel_mode="l1",
        l_pix=args.l_pix, l_grad=args.l_grad, l_freq=args.l_freq,
        l_perc=args.l_perc, freq_cutoff=args.freq_cutoff
    ).to(device)

    lpips_metric = LPIPSWrapper(net=args.lpips_net, device=device) if args.lpips else None

    # train
    G.train()
    D.train()
    step = start_step
    t0 = time.time()
    val_dir = f"{args.val_save_dir}/x{args.scale}"
    lr_aug_dir = f"{exp_dir}/LRaugs"
    ckpt_counter = 0

    while step < args.steps:
        for lr_img, hr_img in train_dl:
            step += 1
            lr_img = lr_img.to(device, non_blocking=True)
            hr_img = hr_img.to(device, non_blocking=True)

            # Save the first training batch's LR augs for quick sanity-checking
            if args.save_lr_augs and step == (start_step + 1):
                _save_lr_aug_batch(
                    lr_img,
                    out_dir=lr_aug_dir,
                    step=step,
                    max_save=args.lr_aug_max_save,
                    nrow=args.lr_aug_nrow,
                    upscale_to=hr_img.shape[-2:],
                )
                logger.info(f"[LR-AUG] saved first batch @ step {step} to {lr_aug_dir}")

            # --------------------
            # 1) Update D (hinge)
            # --------------------
            with torch.cuda.amp.autocast(enabled=True):
                with torch.no_grad():
                    fake = G(lr_img)  # do NOT clamp before loss
                real_logits, _ = D(hr_img, return_feats=True)
                fake_logits, _ = D(fake.detach(), return_feats=True)
                loss_D = d_hinge(real_logits, fake_logits)

            opt_D.zero_grad(set_to_none=True)
            scaler_D.scale(loss_D).backward()
            torch.nn.utils.clip_grad_norm_(D.parameters(), max_norm=1.0)
            scaler_D.step(opt_D)
            scaler_D.update()
            sched_D.step()

            # --------------------
            # 2) Update G (rec + adv + FM)
            # --------------------
            with torch.cuda.amp.autocast(enabled=True):
                fake = G(lr_img)  # forward again after D step

                loss_rec = rec_loss(fake.clamp(0, 1), hr_img)  # clamp only for rec terms

                fake_logits, fake_feats = D(fake, return_feats=True)
                loss_adv = g_hinge(fake_logits)

                _, real_feats = D(hr_img, return_feats=True)
                loss_fm = feature_matching(real_feats, fake_feats)

                adv_w = ramp(args.adv_weight, step, args.adv_warmup)
                loss_G = loss_rec + adv_w * loss_adv + args.fm_weight * loss_fm

            opt_G.zero_grad(set_to_none=True)
            scaler_G.scale(loss_G).backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=1.0)
            scaler_G.step(opt_G)
            scaler_G.update()
            sched_G.step()

            if step % args.log_every == 0:
                dt = time.time() - t0
                with torch.no_grad():
                    train_psnr = psnr(fake.detach().float().clamp(0, 1), hr_img.detach().float()).item()
                logger.info(
                    f"step {step}/{args.steps} | "
                    f"G {loss_G.item():.4f} (rec {loss_rec.item():.4f}, adv {loss_adv.item():.4f} w={adv_w:.1e}, fm {loss_fm.item():.4f}) | "
                    f"D {loss_D.item():.4f} | "
                    f"trainPSNR {train_psnr:.2f} | "
                    f"lrG {sched_G.get_last_lr()[0]:.2e} lrD {sched_D.get_last_lr()[0]:.2e} | "
                    f"{dt/args.log_every:.3f}s/it"
                )
                t0 = time.time()

            if step % args.val_every == 0:
                maybe_dir = None
                if (args.val_save_dir is not None) and (step % args.val_save_every == 0):
                    maybe_dir = val_dir

                v_psnr, v_ssim, v_lpips = validate(
                    G, val_dl_clean, device,
                    save_dir=None, step=step,
                    scale=args.scale, max_save=args.val_max_save,
                    lpips_metric=lpips_metric
                )
                msg = f"[VAL/clean] step {step} | PSNR {v_psnr:.2f} dB | SSIM {v_ssim:.4f}"
                if v_lpips is not None:
                    msg += f" | LPIPS {v_lpips:.4f}"
                logger.info(msg)

                if val_dl_deg is not None:
                    vd_psnr, vd_ssim, vd_lpips = validate(
                        G, val_dl_deg, device,
                        save_dir=maybe_dir, step=step,
                        scale=args.scale, max_save=args.val_max_save,
                        lpips_metric=lpips_metric
                    )
                    msgd = f"[VAL/degraded] step {step} | PSNR {vd_psnr:.2f} dB | SSIM {vd_ssim:.4f}"
                    if vd_lpips is not None:
                        msgd += f" | LPIPS {vd_lpips:.4f}"
                    logger.info(msgd)

                save_ckpt(
                    {
                        "G": G.state_dict(),
                        "D": D.state_dict(),
                        "opt_G": opt_G.state_dict(),
                        "opt_D": opt_D.state_dict(),
                        "sched_G": sched_G.state_dict(),
                        "sched_D": sched_D.state_dict(),
                        "scaler_G": scaler_G.state_dict(),
                        "scaler_D": scaler_D.state_dict(),
                        "step": step,
                        "val_psnr": v_psnr,
                        "val_ssim": v_ssim,
                        "val_lpips": v_lpips,
                    },
                    ckpt_path.replace(".pt", "_" + str(step) + "_GD.pt"),
                )

                ckpt_counter += 1

                # optional: save LR augmentation samples every N checkpoints
                if args.save_lr_augs and args.lr_aug_save_every_ckpts > 0:
                    if (ckpt_counter % args.lr_aug_save_every_ckpts) == 0:
                        _save_lr_aug_batch(
                            lr_img,
                            out_dir=lr_aug_dir,
                            step=step,
                            max_save=args.lr_aug_max_save,
                            nrow=args.lr_aug_nrow,
                            upscale_to=hr_img.shape[-2:],
                        )
                        logger.info(
                            f"[LR-AUG] saved batch @ step {step} (every {args.lr_aug_save_every_ckpts} ckpts) to {lr_aug_dir}"
                        )

                logger.info(f"[CKPT] saved step snapshot: {ckpt_path.replace('.pt', '_' + str(step) + '_GD.pt')}")

            if step >= args.steps:
                break

    # final saves
    save_ckpt(
        {
            "G": G.state_dict(),
            "D": D.state_dict(),
            "opt_G": opt_G.state_dict(),
            "opt_D": opt_D.state_dict(),
            "sched_G": sched_G.state_dict(),
            "sched_D": sched_D.state_dict(),
            "scaler_G": scaler_G.state_dict(),
            "scaler_D": scaler_D.state_dict(),
            "step": step,
        },
        ckpt_path.replace(".pt", "_last_GD.pt"),
    )
    torch.save(G.state_dict(), ckpt_path.replace(".pt", "_last_G.pt"))
    logger.info("Done.")


if __name__ == "__main__":
    main()