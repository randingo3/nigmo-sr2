# train_sisr.py
import os, math, time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import argparse
from datetime import datetime
import shutil

import torchvision.utils as vutils
import torch.nn.functional as F


from sisr_data_paired import PairedSISRDataset
from sisr_data import TileSRDataset
from sisr_model import EDSRLite
from sisr_losses import CompositeLoss
from metrics import psnr, ssim


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default="data")
    ap.add_argument("--expname", type=str, required=True, help="experiment name")
    ap.add_argument("--dataset", type=str, required=True, help="dataset name under data/, e.g., datasetname")
    ap.add_argument("--scale", type=int, default=None, help="1/2/4 or omit to infer from sizes")
    ap.add_argument("--hr_crop", type=int, default=128)
    ap.add_argument("--crop_mode", type=str, default="random", choices=["random","center"])
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--resume", type=str, default=None, help="path to a full checkpoint to resume")
    ap.add_argument("--pretrained", type=str, default=None, help="path to a model-only checkpoint to init from")
    # (add any other flags you want)
    return ap.parse_args()
args = parse_args()

exp_name = args.expname
dataset_name = args.dataset

def save_ckpt(state, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)

def _save_triplets(lr, sr, hr, out_dir, step, scale, max_save=4):
    os.makedirs(out_dir, exist_ok=True)
    B = min(lr.size(0), max_save)
    for i in range(B):
        # upsample LR to HR size for visualization
        if scale == 1:
            lr_up = lr[i:i+1]
        else:
            lr_up = F.interpolate(lr[i:i+1], size=hr.shape[-2:], mode="bicubic", align_corners=False)
        row = torch.cat([lr_up, sr[i:i+1].clamp(0,1), hr[i:i+1]], dim=-1)  # concat along width
        fname = os.path.join(out_dir, f"step{step:06d}_idx{i}.png")
        vutils.save_image(row, fname)


def validate(model, val_loader, device, *, save_dir=None, step=None, scale=2, max_save=4):
    model.eval()
    psnr_list, ssim_list = [], []
    saved = False
    with torch.no_grad():
        for lr, hr in val_loader:
            lr, hr = lr.to(device), hr.to(device)
            sr = model(lr).clamp(0,1)
            psnr_list.append(psnr(sr, hr).item())
            ssim_list.append(ssim(sr, hr).item())
            # save only on the first batch to avoid spamming
            if (save_dir is not None) and (step is not None) and not saved:
                _save_triplets(lr, sr, hr, save_dir, step, scale, max_save)
                saved = True
    model.train()
    return sum(psnr_list)/len(psnr_list), sum(ssim_list)/len(ssim_list)

def _strip_module_prefix(state_dict):
    # handles checkpoints saved under DataParallel/DistributedDataParallel
    if any(k.startswith("module.") for k in state_dict.keys()):
        return {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    return state_dict

def load_resume(path, model, opt, scheduler, scaler, device):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(_strip_module_prefix(ckpt["model"]), strict=True)
    opt.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    if "scaler" in ckpt and isinstance(scaler, torch.cuda.amp.GradScaler):
        scaler.load_state_dict(ckpt["scaler"])
    step = int(ckpt.get("step", 0))
    best_psnr = float(ckpt.get("val_psnr", -1e9))
    print(f"Resumed from {path} @ step {step} | best PSNR {best_psnr:.2f}")
    return step, best_psnr

def load_pretrained(path, model, device, strict=False):
    ckpt = torch.load(path, map_location=device)
    state = ckpt.get("model", ckpt)  # allow loading a raw state_dict file
    state = _strip_module_prefix(state)
    missing, unexpected = model.load_state_dict(state, strict=strict)
    # If strict=False, PyTorch returns IncompatibleKeys; print for visibility
    try:
        print(f"Loaded pretrained from {path} (strict={strict}). "
              f"Missing: {len(missing)} Unexpected: {len(unexpected)}")
    except:
        pass
def rename_old_expfolder():
    # ---- Rename Existing Experiment Folder ----
    folder_name = f"checkpoints/{exp_name}"
    if os.path.isdir(folder_name):
        print(folder_name+" detected as existing folder")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        archived_name = f"{folder_name}_archived_{timestamp}"
        shutil.move(folder_name, archived_name)
        print(folder_name+" has been renamed to "+archived_name)

def main():
    # ---- config (edit these first) ----
    scale = 2              # 1, 2, 4
    hr_crop = 128          # 128/192/256 etc.
    crop_mode = "random"   # "random" or "center"
    batch_size = args.batch_size
    n_resblocks = 115
    n_feats = 64
    steps = args.steps
    valid_every = 1000
    lr_init = 2e-4
    wd = 1e-4
    ckpt_path = f"checkpoints/{exp_name}/sisr_x{scale}_r{n_resblocks}_f{n_feats}.pt"
    val_save_dir = f"checkpoints/{exp_name}/val_vis"     # set to None to disable saving
    save_val_images_every = 1000            # save triplets every N steps
    val_max_save = 4                        # images per validation to save


    # loss weights (crisp by design) -- First Session
    #loss_cfg = dict(pixel_mode="l1", l_pix=1.0, l_grad=0.1, l_freq=0.05, l_perc=0.0, freq_cutoff=0.25)
    # Updated weights for dbpromoimages-v2
    loss_cfg = dict(pixel_mode="l1", l_pix=0.7, l_grad=0.15, l_freq=0.10, l_perc=0.05, freq_cutoff=0.20)

    # degrade options (simulate realistic LR for scale>1)
    blur_p, noise_p = 0.2, 0.2

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- data ----
    train_hr = f"{args.data_root}/{dataset_name}/HR"
    train_lr = f"{args.data_root}/{dataset_name}/LR"
    val_hr   = f"{args.data_root}/{dataset_name}/valHR"
    val_lr   = f"{args.data_root}/{dataset_name}/valLR"

    train_ds = PairedSISRDataset(
        hr_dir=f"data/{dataset_name}/HR",
        lr_dir=f"data/{dataset_name}/LR",
        hr_crop_size=128,
        scale=None,                  # infer (x2 for 256→128)
        crop_mode="random",
        # --- a sane starting point ---
        hflip_prob=0.5, vflip_prob=0.0, rot90_prob=0.0,
        color_jitter_prob=0.3,       # ON: mild jitter to both HR & LR
        cj_brightness=0.1, cj_contrast=0.1, cj_saturation=0.1, cj_hue=0.02,
        blur_prob=0.0,               # OFF: your LR already has AE degradations
        blur_apply_to="lr_only"
)
    val_ds = PairedSISRDataset(
        hr_dir=val_hr,
        lr_dir=val_lr,
        hr_crop_size=args.hr_crop,
        scale=args.scale,         # keep same scale as train
        crop_mode="center",
        antialias=True
    )

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=8, pin_memory=True, drop_last=True)
    val_dl   = DataLoader(val_ds, batch_size=8, shuffle=False,
                          num_workers=4, pin_memory=True)
    # ---- model / opt ----
    model = EDSRLite(scale=scale, n_feats=n_feats, n_resblocks=n_resblocks).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_init, weight_decay=wd, betas=(0.9, 0.99))
    # cosine decay with warmup
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_init*0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    crit = CompositeLoss(**loss_cfg).to(device)

    # ---- train ----
    model.train()
    start_step = 0
    best_psnr = -1e9

    if args.resume and args.pretrained:
        raise ValueError("Use either --resume or --pretrained, not both.")

    if args.resume is not None:
        start_step, best_psnr = load_resume(args.resume, model, opt, scheduler, scaler, device)
    elif args.pretrained is not None:
        load_pretrained(args.pretrained, model, device, strict=False)
        # keep start_step = 0, new optimizer/scheduler state

    rename_old_expfolder()
    
    step = start_step
    print(f"Total target steps: {args.steps} | starting at step {step}")
    t0 = time.time()
    while step < steps:
        for lr_img, hr_img in train_dl:
            step += 1
            lr_img = lr_img.to(device, non_blocking=True)
            hr_img = hr_img.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=True):
                sr = model(lr_img)
                sr = sr.clamp(0,1)
                loss = crit(sr, hr_img)

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(opt)
            scaler.update()
            scheduler.step()

            if step % 100 == 0:
                dt = time.time() - t0
                print(f"step {step}/{steps} | loss {loss.item():.4f} | lr {scheduler.get_last_lr()[0]:.2e} | {dt/100:.3f}s/it")
                t0 = time.time()

            if step % valid_every == 0:
                maybe_dir = None
                if (val_save_dir is not None) and (step % save_val_images_every == 0):
                    maybe_dir = val_save_dir
                v_psnr, v_ssim = validate(model, val_dl, device,
                                        save_dir=maybe_dir, step=step, scale=scale, max_save=val_max_save)
                print(f"[VAL] step {step} | PSNR {v_psnr:.2f} dB | SSIM {v_ssim:.4f}")
                #if v_psnr > best_psnr:
                    #best_psnr = v_psnr
                    #move below into this condition to re-enable best psnr saving
                save_ckpt({
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "step": step,
                    "val_psnr": v_psnr,
                    "val_ssim": v_ssim,
                    "cfg": {
                        "scale": scale, "n_feats": n_feats, "n_resblocks": n_resblocks,
                        "hr_crop": hr_crop, "batch_size": batch_size, "total_steps": steps
                    }
                }, ckpt_path.replace(".pt", "_"+str(step)+".pt"))
                print(f"  saved best to {ckpt_path}.")


            if step >= steps:
                break

    # final save
    save_ckpt({"model": model.state_dict(), "step": step}, ckpt_path.replace(".pt", "_last.pt"))
    print("Done.")

if __name__ == "__main__":
    main()
