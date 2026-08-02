#test
# train_sisr_gan.py
import os, time, argparse, shutil, logging
from datetime import datetime
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sisr_model import EDSRLite
from sisr_losses import CompositeLoss
from sisr_discriminator import PatchDiscriminator
from gan_losses import d_hinge, g_hinge, feature_matching
from sisr_data_paired import PairedSISRDataset
from metrics import psnr, ssim
from lpips_metric import LPIPSWrapper  # optional; use --lpips

import torchvision.utils as vutils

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

def _save_triplets(lr, sr, hr, out_dir, step, scale, max_save=4):
    os.makedirs(out_dir, exist_ok=True)
    B = min(lr.size(0), max_save)
    for i in range(B):
        if scale == 1:
            lr_up = lr[i:i+1]
        else:
            lr_up = F.interpolate(lr[i:i+1], size=hr.shape[-2:], mode="bicubic", align_corners=False)
        row = torch.cat([lr_up, sr[i:i+1].clamp(0,1), hr[i:i+1]], dim=-1)
        vutils.save_image(row, os.path.join(out_dir, f"step{step:06d}_idx{i}.png"))

def validate(model, val_loader, device, *, save_dir=None, step=None, scale=2, max_save=4, lpips_metric=None):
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
    if warmup <= 0: return weight
    return weight * min(1.0, step / float(warmup))

def rename_old_expfolder(exp_name):
    # ---- Rename Existing Experiment Folder ----
    folder_name = f"checkpoints/{exp_name}"
    if os.path.isdir(folder_name):
        print(folder_name+" detected as existing folder")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        archived_name = f"{folder_name}_archived_{timestamp}"
        shutil.move(folder_name, archived_name)
        print(folder_name+" has been renamed to "+archived_name)

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", type=str, required=True, default="local", choices=["local", "colab"], help="colab or local")
    ap.add_argument("--data_root", type=str, default="data")
    ap.add_argument("--expname", type=str, required=True, help="experiment name")
    ap.add_argument("--dataset", type=str, required=True, help="dataset name under data/, e.g., datasetname")
    ap.add_argument("--scale", type=int, default=None)  # None -> infer
    ap.add_argument("--hr_crop", type=int, default=256)
    ap.add_argument("--crop_mode", type=str, default="random", choices=["random","center"])
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--val_every", type=int, default=1000)

    # generator arch
    ap.add_argument("--n_feats", type=int, default=64)
    ap.add_argument("--n_resblocks", type=int, default=115)

    # opt
    ap.add_argument("--lr_G", type=float, default=1e-4)
    ap.add_argument("--lr_D", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)

    # reconstruction loss (keep your “Option A” vibe but lighter)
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

    # pretrained / resume
    ap.add_argument("--pretrained", type=str, default=None, help="generator weights only")
    ap.add_argument("--resume", type=str, default=None, help="resume full GAN training (G+D)")

    # validation viz
    ap.add_argument("--val_save_dir", type=str, default="val_vis_gan")
    ap.add_argument("--val_save_every", type=int, default=1000)
    ap.add_argument("--val_max_save", type=int, default=4)

    # LPIPS reporting
    ap.add_argument("--lpips", action="store_true")
    ap.add_argument("--lpips_net", type=str, default="vgg", choices=["vgg","alex","squeeze"])
    return ap.parse_args()

def main():
    args = parse_args()
    ckpt_path = f"checkpoints/{args.expname}/sisr_gan_x{args.scale}_r{args.n_resblocks}_f{args.n_feats}.pt"
    args.val_save_dir = f"checkpoints/{args.expname}/val_vis_gan"
    
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # data
    if args.host=="local":
            hr_dir=f"{args.data_root}/{args.dataset}/HR"
            lr_dir=f"{args.data_root}/{args.dataset}/LR"
            valhr_dir=f"{args.data_root}/{args.dataset}/valHR"
            vallr_dir=f"{args.data_root}/{args.dataset}/valLR"
    else:
        hr_dir=f"/content/dataset/HR"
        lr_dir=f"/content/dataset/LR"
        valhr_dir=f"/content/dataset/valHR"
        vallr_dir=f"/content/dataset/valLR"

    train_ds = PairedSISRDataset(
        hr_dir=hr_dir,
        lr_dir=lr_dir,
        hr_crop_size=args.hr_crop,
        scale=args.scale,
        crop_mode=args.crop_mode,
        # keep your aug defaults
        hflip_prob=0.5, vflip_prob=0.0, rot90_prob=0.0,
        color_jitter_prob=0.3, cj_brightness=0.1, cj_contrast=0.1, cj_saturation=0.1, cj_hue=0.02,
        blur_prob=0.0, blur_apply_to="lr_only"
    )
    val_ds = PairedSISRDataset(
        hr_dir=valhr_dir,
        lr_dir=vallr_dir,
        hr_crop_size=args.hr_crop,
        scale=args.scale,
        crop_mode="center"
    )
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=8, pin_memory=True, drop_last=True)
    val_dl   = DataLoader(val_ds, batch_size=8, shuffle=False,
                          num_workers=4, pin_memory=True)

    # models
    G = EDSRLite(scale=train_ds.req_scale or args.scale or 2,
                 n_feats=args.n_feats, n_resblocks=args.n_resblocks).to(device)
    D = PatchDiscriminator(in_ch=3, base=args.D_base, n_layers=args.D_layers, spectral=True).to(device)

    # load pretrained G or resume both
    scaler_G = torch.cuda.amp.GradScaler(enabled=True)
    scaler_D = torch.cuda.amp.GradScaler(enabled=True)
    opt_G = torch.optim.AdamW(G.parameters(), lr=args.lr_G, weight_decay=args.wd, betas=(0.9, 0.99))
    opt_D = torch.optim.AdamW(D.parameters(), lr=args.lr_D, weight_decay=0.0, betas=(0.9, 0.99))
    sched_G = torch.optim.lr_scheduler.CosineAnnealingLR(opt_G, T_max=args.steps, eta_min=args.lr_G*0.1)
    sched_D = torch.optim.lr_scheduler.CosineAnnealingLR(opt_D, T_max=args.steps, eta_min=args.lr_D*0.1)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        G.load_state_dict(ckpt["G"])
        D.load_state_dict(ckpt["D"])
        opt_G.load_state_dict(ckpt["opt_G"])
        opt_D.load_state_dict(ckpt["opt_D"])
        sched_G.load_state_dict(ckpt["sched_G"])
        sched_D.load_state_dict(ckpt["sched_D"])
        if "scaler_G" in ckpt: scaler_G.load_state_dict(ckpt["scaler_G"])
        if "scaler_D" in ckpt: scaler_D.load_state_dict(ckpt["scaler_D"])
        start_step = int(ckpt.get("step", 0))
        best_psnr = float(ckpt.get("val_psnr", -1e9))
        print(f"Resumed @ step {start_step}")
    else:
        start_step = 0
        best_psnr = -1e9
        if args.pretrained:
            pt = torch.load(args.pretrained, map_location=device)
            if "G" in pt:
                state = pt["G"]
            elif "model" in pt:
                state = pt["model"]
            else:
                state = pt
            G.load_state_dict(state, strict=True)

    # losses
    rec_loss = CompositeLoss(pixel_mode="l1",
                             l_pix=args.l_pix, l_grad=args.l_grad, l_freq=args.l_freq,
                             l_perc=args.l_perc, freq_cutoff=args.freq_cutoff).to(device)

    lpips_metric = LPIPSWrapper(net=args.lpips_net, device=device) if args.lpips else None

    # train
    G.train(); D.train()
    step = start_step
    t0 = time.time()
    val_dir = f"{args.val_save_dir}/x{train_ds.req_scale or args.scale or 2}"

    rename_old_expfolder(args.expname)
    exp_dir = f"checkpoints/{args.expname}"
    os.makedirs(exp_dir, exist_ok=True)
    logger = setup_logger(f"{exp_dir}/train.log")
    logger.info(f"Experiment: {args.expname} | dataset: {args.dataset} | device: {device}")
    logger.info("Args: " + " ".join([f"{k}={v}" for k, v in sorted(vars(args).items())]))

    while step < args.steps:
        for lr_img, hr_img in train_dl:
            step += 1
            lr_img = lr_img.to(device, non_blocking=True)
            hr_img = hr_img.to(device, non_blocking=True)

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
                # Reconstruction/perceptual losses
                loss_rec = rec_loss(fake.clamp(0,1), hr_img)  # clamp only for rec terms
                # Adversarial
                fake_logits, fake_feats = D(fake, return_feats=True)
                loss_adv = g_hinge(fake_logits)
                # Feature matching (recompute real feats under current D)
                real_logits, real_feats = D(hr_img, return_feats=True)
                loss_fm = feature_matching(real_feats, fake_feats)

                adv_w = ramp(args.adv_weight, step, args.adv_warmup)
                loss_G = loss_rec + adv_w * loss_adv + args.fm_weight * loss_fm

            opt_G.zero_grad(set_to_none=True)
            scaler_G.scale(loss_G).backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=1.0)
            scaler_G.step(opt_G)
            scaler_G.update()
            sched_G.step()

            if step % 100 == 0:
                dt = time.time() - t0
                print(f"step {step}/{args.steps} | "
                      f"rec {loss_rec.item():.4f} | D {loss_D.item():.4f} | "
                      f"adv {loss_adv.item():.4f} (w={adv_w:.1e}) | fm {loss_fm.item():.4f} | "
                      f"lrG {sched_G.get_last_lr()[0]:.2e} lrD {sched_D.get_last_lr()[0]:.2e} | "
                      f"{dt/100:.3f}s/it")
                t0 = time.time()

            if step % args.val_every == 0:
                maybe_dir = None
                if (args.val_save_dir is not None) and (step % args.val_save_every == 0):
                    maybe_dir = val_dir
                v_psnr, v_ssim, v_lpips = validate(G, val_dl, device,
                                                   save_dir=maybe_dir, step=step,
                                                   scale=train_ds.req_scale or args.scale or 2,
                                                   max_save=args.val_max_save, lpips_metric=lpips_metric)
                msg = f"[VAL] step {step} | PSNR {v_psnr:.2f} dB | SSIM {v_ssim:.4f}"
                if v_lpips is not None: msg += f" | LPIPS {v_lpips:.4f}"
                print(msg)
                #if v_psnr > best_psnr:
                    #best_psnr = v_psnr
                save_ckpt({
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
                }, ckpt_path.replace(".pt", "_"+str(step)+"_GD.pt"))
                # model-only snapshot for inference
                #torch.save(G.state_dict(), ckpt_path.replace(".pt", "_"+str(step)+"_G.pt"))
                print(f"  saved best to {ckpt_path}.")

            if step >= args.steps:
                break

    # final saves
    save_ckpt({
        "G": G.state_dict(), "D": D.state_dict(),
        "opt_G": opt_G.state_dict(), "opt_D": opt_D.state_dict(),
        "sched_G": sched_G.state_dict(), "sched_D": sched_D.state_dict(),
        "scaler_G": scaler_G.state_dict(), "scaler_D": scaler_D.state_dict(),
        "step": step
    }, ckpt_path.replace(".pt", "_last_GD.pt"))
    torch.save(G.state_dict(), ckpt_path.replace(".pt", "_last_G.pt"))
    print("Done.")

if __name__ == "__main__":
    main()

