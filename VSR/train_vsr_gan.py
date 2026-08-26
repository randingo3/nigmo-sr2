# train_vsr_gan.py
import os, time, argparse, math, shutil, sys
from datetime import datetime
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from vsr_model import VSRNet, PropVSRNet
from distill import smart_depth_remap_pretrained
from vsr_losses import CompositeLoss, TemporalWarpConsistencyLoss, GTTemporalHighFreqDeltaLoss
from vsr_discriminator import PatchDiscriminator
from gan_losses import d_hinge, g_hinge, feature_matching
from metrics import psnr, ssim
from lpips_metric import LPIPSWrapper  # optional; use --lpips

import torchvision.utils as vutils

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


def log_resolved_args(args):
    """Log the complete resolved argparse configuration, including defaults."""
    print("[args] command: " + " ".join(sys.argv))
    print("[args] resolved configuration:")
    for key, value in sorted(vars(args).items()):
        print(f"[args]   {key} = {value!r}")
    print("[args] end configuration")

def _extract_g_state(obj):
    if isinstance(obj, dict):
        for k in ("G","generator","model","state_dict"):
            if isinstance(obj.get(k), dict):
                return obj[k]
        if obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
            return obj
    raise ValueError("No generator state_dict found.")

def _strip_module(sd):
    return { (k[7:] if k.startswith("module.") else k): v
             for k, v in sd.items() if isinstance(v, torch.Tensor) }

def _looks_like_vsr(sd_keys):
    pfx = ("feat.", "trunk.", "ups.", "tail.")
    return any(k.startswith(pfx) for k in sd_keys)

def _looks_like_sisr(sd_keys):
    return any(k.startswith("head.") for k in sd_keys) and any(k.startswith("tail.") for k in sd_keys)

def load_sisr_into_vsr(G, path, device):
    """Lean SISR→VSR loader: head->feat.0, body->trunk, upsample->ups, tail->tail."""
    obj = torch.load(path, map_location=device)
    sisr = _strip_module(_extract_g_state(obj))
    gsd  = G.state_dict()
    mapped = {}

    # head -> feat.0
    for name in ("weight","bias"):
        sk, dk = f"head.{name}", f"feat.0.{name}"
        if sk in sisr and dk in gsd and sisr[sk].shape == gsd[dk].shape:
            mapped[dk] = sisr[sk]

    # body[i] -> trunk[i] (two convs: 0 and 2)
    i = 0
    while f"trunk.{i}.body.0.weight" in gsd and f"body.{i}.body.0.weight" in sisr:
        for a in ("0","2"):
            skw, skb = f"body.{i}.body.{a}.weight", f"body.{i}.body.{a}.bias"
            dkw, dkb = f"trunk.{i}.body.{a}.weight", f"trunk.{i}.body.{a}.bias"
            if skw in sisr and dkw in gsd and sisr[skw].shape == gsd[dkw].shape: mapped[dkw] = sisr[skw]
            if skb in sisr and dkb in gsd and sisr[skb].shape == gsd[dkb].shape: mapped[dkb] = sisr[skb]
        i += 1

    # tail.0.* (upsampler convs) -> ups.*
    src_up = sorted([k for k in sisr if k.startswith("tail.0.") and k.endswith(".weight")],
                    key=lambda k: int(k.split(".")[2]))
    dst_up = sorted([k for k in gsd  if k.startswith("ups.")     and k.endswith(".weight")],
                    key=lambda k: int(k.split(".")[1]))
    for sk, dk in zip(src_up, dst_up):
        if sisr[sk].shape == gsd[dk].shape:
            mapped[dk] = sisr[sk]
            bsk, bdk = sk.replace(".weight",".bias"), dk.replace(".weight",".bias")
            if bsk in sisr and bdk in gsd and sisr[bsk].shape == gsd[bdk].shape:
                mapped[bdk] = sisr[bsk]

    # tail.1.* (final conv) -> tail.*
    for name in ("weight","bias"):
        sk, dk = f"tail.1.{name}", f"tail.{name}"
        if sk in sisr and dk in gsd and sisr[sk].shape == gsd[dk].shape:
            mapped[dk] = sisr[sk]

    missing, unexpected = G.load_state_dict(mapped, strict=False)
    print(f"[SISR→VSR] copied {len(mapped)} tensors | missing={len(missing)} | unexpected={len(unexpected)}")

def load_pretrained_G_flex(G, path, device):
    obj = torch.load(path, map_location=device)
    sd  = _strip_module(_extract_g_state(obj))
    keys = sd.keys()
    if _looks_like_vsr(keys):
        inc = G.load_state_dict(sd, strict=False)
        print(f"[pretrained][VSR] loaded: missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}")
    elif _looks_like_sisr(keys):
        load_sisr_into_vsr(G, path, device)
        print(f"[pretrained][SISR→VSR] mapped from {os.path.basename(path)}")
    else:
        inc = G.load_state_dict(sd, strict=False)
        print(f"[pretrained][raw] loaded: missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}")

def load_pretrained_discriminators(D, Dt, path, device):
    obj = torch.load(path, map_location=device)

    if isinstance(obj, dict) and isinstance(obj.get("D"), dict):
        inc = D.load_state_dict(_strip_module(obj["D"]), strict=False)
        print(f"[pretrained][D] loaded: missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}")
    else:
        print("[pretrained][D] no 'D' found; skipped.")

    if isinstance(obj, dict) and isinstance(obj.get("Dt"), dict):
        inc = Dt.load_state_dict(_strip_module(obj["Dt"]), strict=False)
        print(f"[pretrained][Dt] loaded: missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}")
    else:
        print("[pretrained][Dt] no 'Dt' found; skipped.")

def _center_crop_seq(lr_seq, hr_seq, hr_crop, scale):
    """
    lr_seq, hr_seq: lists of tensors [B,3,H,W]
    hr_crop: size on HR. lr_crop derived = hr_crop//scale
    Returns cropped copies (no grads).
    """
    if hr_crop <= 0:
        return lr_seq, hr_seq
    lr_crop = max(1, hr_crop // scale)

    B, C, Hlr, Wlr = lr_seq[0].shape
    Hhr, Whr = hr_seq[0].shape[-2:]

    # clamp to valid multiples
    lr_crop = min(lr_crop, Hlr, Wlr)
    hr_crop = min(hr_crop, Hhr, Whr)
    # re-sync multiple
    hr_crop = (lr_crop * scale)

    y0_lr = max(0, (Hlr - lr_crop)//2)
    x0_lr = max(0, (Wlr - lr_crop)//2)
    y0_hr = y0_lr * scale
    x0_hr = x0_lr * scale

    lr_seq_c = [x[..., y0_lr:y0_lr+lr_crop, x0_lr:x0_lr+lr_crop].contiguous() for x in lr_seq]
    hr_seq_c = [x[..., y0_hr:y0_hr+hr_crop, x0_hr:x0_hr+hr_crop].contiguous() for x in hr_seq]
    return lr_seq_c, hr_seq_c

def _save_triplets_seq(lr_seq, sr_seq, hr_seq, out_dir, seq_name, step, scale, max_save=300):
    """
    lr_seq, sr_seq, hr_seq: lists of tensors [B,3,H,W] for each frame in a sequence (same B)
    Save up to max_save frames for the first batch only.
    """
    os.makedirs(out_dir, exist_ok=True)
    B = lr_seq[0].size(0)
    save_b = min(B, 1)  # save only the first item in the batch to keep grids compact
    T = len(lr_seq)
    idxs = list(range(min(T, max_save)))
    for t in idxs:
        lr_t = lr_seq[t][:save_b]
        sr_t = sr_seq[t][:save_b].clamp(0,1)
        hr_t = hr_seq[t][:save_b]
        if scale == 1:
            lr_up = lr_t
        else:
            lr_up = F.interpolate(lr_t, size=hr_t.shape[-2:], mode='bicubic', align_corners=False)
        row = torch.cat([lr_up, sr_t, hr_t], dim=-1)
        vutils.save_image(row, os.path.join(out_dir, f"{seq_name}_step{step:06d}_t{t:04d}.png"))

@torch.no_grad()
def validate(model, val_loader, device, *, save_root=None, step=None, scale=2, lpips_metric=None, T=5, val_crop=0, val_max_save=24):
    model.eval()
    p_list, s_list, l_list = [], [], []
    for batch in val_loader:
        lr_seq, hr_seq, seq_name, frame_idxs = batch
        lr_seq = [x.to(device) for x in lr_seq]
        hr_seq = [x.to(device) for x in hr_seq]
        if val_crop and val_crop > 0:
            lr_seq, hr_seq = _center_crop_seq(lr_seq, hr_seq, val_crop, scale)
        sr_seq = model.infer_sequence(lr_seq, T=T)
        seq_psnr = [psnr(sr_seq[i], hr_seq[i]).item() for i in range(len(sr_seq))]
        seq_ssim = [ssim(sr_seq[i], hr_seq[i]).item() for i in range(len(sr_seq))]
        p_list.append(sum(seq_psnr)/len(seq_psnr))
        s_list.append(sum(seq_ssim)/len(seq_ssim))
        if lpips_metric is not None:
            lp = torch.stack([lpips_metric(sr_seq[i].clamp(0,1), hr_seq[i]).mean()
                              for i in range(len(sr_seq))]).mean().item()
            l_list.append(lp)
        if (save_root is not None) and (step is not None):
            out_dir = os.path.join(save_root, seq_name[0])
            _save_triplets_seq(
                lr_seq,
                sr_seq,
                hr_seq,
                out_dir,
                seq_name[0],
                step,
                scale,
                max_save=val_max_save
            )
    model.train()
    psnr_avg = sum(p_list)/len(p_list) if p_list else 0.0
    ssim_avg = sum(s_list)/len(s_list) if s_list else 0.0
    lpips_avg = (sum(l_list)/len(l_list)) if l_list else None
    return psnr_avg, ssim_avg, lpips_avg

def save_ckpt(state, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)

def ramp(weight, step, warmup):
    if warmup <= 0: return weight
    return weight * min(1.0, step / float(warmup))

def rename_old_expfolder(exp_name):
    folder_name = f"checkpoints/{exp_name}"
    if os.path.isdir(folder_name):
        print(folder_name+" detected as existing folder")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        archived_name = f"{folder_name}_archived_{timestamp}"
        shutil.move(folder_name, archived_name)
        print(folder_name+" has been renamed to "+archived_name)

def set_requires_grad(model, flag):
    for p in model.parameters():
        p.requires_grad_(flag)

def _legacy_generator_triplet(G, lr_stack):
    """Original independent prev/center/next generation for non-causal models."""
    if len(lr_stack) < 3:
        x = G(lr_stack)
        return [x, x, x]
    prev_window = [lr_stack[0]] + lr_stack[:-1]
    next_window = lr_stack[1:] + [lr_stack[-1]]
    return [G(prev_window), G(lr_stack), G(next_window)]


def _causal_generator_unroll(G, lr_frames, T, unroll, bptt=0):
    """Generate U consecutive center outputs while carrying post-refine state.

    ``bptt`` controls how many final outputs keep autograd history. Earlier
    outputs are recurrent burn-in under no_grad, so a long temporal state can be
    presented to the post-refiner without retaining U complete backbone graphs.
    bptt=0 means full backprop through the entire unroll.

    Returns (all_outputs, active_start), where outputs before active_start are
    burn-in and should not be used for generator losses requiring gradients.
    """
    if not (isinstance(G, PropVSRNet) and getattr(G, 'causal_post', False)):
        raise ValueError('_causal_generator_unroll requires PropVSRNet with causal_post enabled')
    if len(lr_frames) < T + unroll - 1:
        raise ValueError(
            f'Need at least T+unroll-1={T + unroll - 1} LR frames, got {len(lr_frames)}'
        )
    if bptt < 0 or bptt > unroll:
        raise ValueError('bptt must be 0 or in [1, unroll]')

    active_start = 0 if bptt == 0 else unroll - bptt
    grad_enabled = torch.is_grad_enabled()
    r = T // 2
    state = None
    outputs = []

    for i in range(unroll):
        window = lr_frames[i:i + T]
        prev_lr = lr_frames[i + r - 1] if i > 0 else None
        keep_grad = grad_enabled and i >= active_start

        if keep_grad:
            out, state = G(
                window,
                prev_post_feat=state,
                prev_lr=prev_lr,
                return_state=True,
            )
        else:
            with torch.no_grad():
                out, state = G(
                    window,
                    prev_post_feat=state,
                    prev_lr=prev_lr,
                    return_state=True,
                )
            # Explicitly sever any prior history at the burn-in/train boundary.
            state = state.detach()
        outputs.append(out)

    return outputs, active_start


def _training_sequences(G, lr_stack, hr_stack, args):
    """Return generated outputs and paired GT/LR center sequences.

    For causal-post training this uses true consecutive T-frame windows from the
    enlarged dataset sample. Legacy/non-causal training keeps the old triplet
    behavior exactly.
    """
    is_causal = isinstance(G, PropVSRNet) and getattr(G, 'causal_post', False)
    if not is_causal:
        sr_seq = _legacy_generator_triplet(G, lr_stack)
        c = len(hr_stack) // 2
        gt_seq = [hr_stack[c - 1], hr_stack[c], hr_stack[c + 1]]
        lr_centers = [lr_stack[c - 1], lr_stack[c], lr_stack[c + 1]]
        return sr_seq, gt_seq, lr_centers, 0

    U = args.causal_unroll
    r = args.T // 2
    sr_seq, active_start = _causal_generator_unroll(
        G, lr_stack, args.T, U, bptt=args.causal_bptt
    )
    gt_seq = [hr_stack[r + i] for i in range(U)]
    lr_centers = [lr_stack[r + i] for i in range(U)]
    return sr_seq, gt_seq, lr_centers, active_start


def _temporal_disc_batch(seq, mode='rgb'):
    """Build a batched collection of local 3-frame temporal discriminator inputs."""
    if len(seq) < 3:
        raise ValueError('Temporal discriminator requires at least 3 outputs')
    xs = []
    for i in range(1, len(seq) - 1):
        prev, center, nxt = seq[i - 1], seq[i], seq[i + 1]
        if mode == 'rgb':
            x = torch.cat([prev, center, nxt], dim=1)
        elif mode == 'delta':
            # Explicitly devote 2/3 of Dt's channels to temporal change.
            x = torch.cat([center, center - prev, nxt - center], dim=1)
        else:
            raise ValueError(f'Unknown temporal discriminator mode: {mode}')
        xs.append(x)
    return torch.cat(xs, dim=0)


def _set_module_grad(module, flag):
    if module is None:
        return
    for p in module.parameters():
        p.requires_grad_(flag)


def _apply_generator_freeze_policy(G, step, args, run_start_step=0):
    """Apply independently timed freezes while always training post_refine.

    Groups for PropVSR:
      pre-temporal = feat + flow + fuse_fwd/bwd/center
      spatial      = trunk + ups + tail
      post-refine  = post_refine (always trainable when enabled)
    """
    set_requires_grad(G, True)
    if not (isinstance(G, PropVSRNet) and getattr(G, 'causal_post', False)):
        return False, False

    freeze_pre_until = run_start_step + args.freeze_pre_temporal
    freeze_spatial_until = run_start_step + args.freeze_spatial
    freeze_pre = args.freeze_pre_temporal > 0 and step <= freeze_pre_until
    freeze_spatial = args.freeze_spatial > 0 and step <= freeze_spatial_until

    if freeze_pre:
        for m in (G.feat, G.flow, G.fuse_fwd, G.fuse_bwd, G.fuse_center):
            _set_module_grad(m, False)
    if freeze_spatial:
        for m in (G.trunk, G.ups, G.tail):
            _set_module_grad(m, False)

    # This experiment exists to teach the dedicated temporal correction path.
    _set_module_grad(G.post_refine, True)
    return freeze_pre, freeze_spatial

def main():
    ap = argparse.ArgumentParser()
    # data
    ap.add_argument("--host", type=str, required=True, default="local", choices=["local", "colab"], help="colab or local")
    ap.add_argument("--data_root", type=str, default="data")
    ap.add_argument("--dataset", type=str, required=True, help="dataset name under data/, e.g., datasetname")
    ap.add_argument('--scale', type=int, default=2)
    ap.add_argument('--hr_crop', type=int, default=128)
    ap.add_argument('--seq_len', type=int, default=None)
    ap.add_argument('--T', type=int, default=5)
    ap.add_argument('--color_aug', action='store_true')

    # training
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--steps', type=int, default=200000)
    ap.add_argument('--val_every', type=int, default=2000)
    ap.add_argument('--print_every', type=int, default=100)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--grad_clip', type=float, default=1.0)

    # generator arch
    ap.add_argument('--n_feats', type=int, default=64)
    ap.add_argument('--n_resblocks', type=int, default=115)
    ap.add_argument('--align_feats', type=int, default=64)
    ap.add_argument('--temporal_mode', type=str, default='offset_attn', choices=['offset_attn','stack_only','propagation'])
    ap.add_argument('--causal_post', action='store_true',
                    help='Enable causal recurrent post-trunk temporal refinement (PropVSR only).')
    ap.add_argument('--causal_post_blocks', type=int, default=3,
                    help='Residual blocks in the lightweight causal post-trunk refiner.')
    ap.add_argument('--causal_unroll', type=int, default=5,
                    help='Consecutive reconstructed outputs carried through causal post state during training (recommended 5-7).')
    ap.add_argument('--causal_bptt', type=int, default=3,
                    help='Final outputs in --causal_unroll that retain generator autograd; 0 = full unroll. Earlier outputs are recurrent burn-in.')
    ap.add_argument('--freeze_spatial', type=int, default=0,
                    help='For causal-post training, freeze trunk/ups/tail for the first N steps of this run (after resume point); 0 disables.')
    ap.add_argument('--freeze_pre_temporal', type=int, default=0,
                    help='For causal-post training, freeze feat/flow/fuse_fwd/fuse_bwd/fuse_center for the first N steps of this run (after resume point); 0 disables.')
    ap.add_argument('--lr_post_mult', type=float, default=1.0,
                    help='Optional LR multiplier for post_refine parameters (1.0 keeps the legacy single optimizer group).')

    # opt
    ap.add_argument('--lr_G', type=float, default=2e-4)
    ap.add_argument('--lr_D', type=float, default=2e-4)
    ap.add_argument('--wd', type=float, default=1e-4)

    # losses
    ap.add_argument('--l_pix', type=float, default=0.5)
    ap.add_argument('--l_grad', type=float, default=0.05)
    ap.add_argument('--l_freq', type=float, default=0.05)
    ap.add_argument('--l_perc', type=float, default=0.10)
    ap.add_argument('--freq_cutoff', type=float, default=0.20)
    ap.add_argument('--l_temp', type=float, default=0.1)
    ap.add_argument('--l_hf_temp_delta', type=float, default=0.0,
                    help='Weight for paired-GT high-frequency temporal-delta supervision; 0 preserves old behavior.')

    # GAN
    ap.add_argument('--adv_weight', type=float, default=1e-3)
    ap.add_argument('--fm_weight', type=float, default=10.0)
    ap.add_argument('--adv_weight_t', type=float, default=1e-3)
    ap.add_argument('--fm_weight_t', type=float, default=10.0)
    ap.add_argument('--adv_warmup', type=int, default=3000)
    ap.add_argument('--D_base', type=int, default=64)
    ap.add_argument('--D_layers', type=int, default=4)
    ap.add_argument('--temporal_disc_mode', type=str, default='rgb', choices=['rgb','delta'],
                    help='Dt input: legacy RGB triplets or [center, center-prev, next-center] temporal deltas.')

    # ckpt / resume
    ap.add_argument('--pretrained', type=str, default=None)
    ap.add_argument('--distill', action='store_true', help='When --pretrained is deeper than --n_resblocks, initialize the smaller G by remapping its trunk across the full teacher depth (initialization only; no KD steps).')
    ap.add_argument("--load_pretrained_D", action="store_true", help="If set, also load D weights from the pretrained checkpoint (no opt/sched).")
    ap.add_argument('--resume', type=str, default=None)
    ap.add_argument('--exp_name', type=str, default='vsr_gan_exp')

    # val viz
    ap.add_argument('--val_save_dir', type=str, default='val_vis_vsr')
    ap.add_argument('--val_save_every', type=int, default=2000)
    ap.add_argument('--val_max_save', type=int, default=30)
    ap.add_argument("--val_crop", type=int, default=0, help="HR crop size for validation; 0 = full frame")
    ap.add_argument('--lpips', action='store_true')

    args = ap.parse_args()

    if args.distill and not args.pretrained and not args.resume:
        ap.error("--distill requires --pretrained (unless --resume is being used, in which case distill is ignored).")
    if args.causal_post and args.temporal_mode != "propagation":
        ap.error("--causal_post is currently supported only with --temporal_mode propagation.")
    if args.causal_post_blocks < 0:
        ap.error("--causal_post_blocks must be >= 0.")
    if args.causal_post and args.T < 3:
        ap.error("--causal_post requires --T >= 3 so a previous center frame is available.")
    if args.causal_post:
        if args.causal_unroll < 3:
            ap.error("--causal_unroll must be >= 3 for temporal training.")
        if args.causal_bptt < 0 or args.causal_bptt > args.causal_unroll:
            ap.error("--causal_bptt must be 0 or <= --causal_unroll.")
        if args.causal_bptt in (1, 2):
            ap.error("--causal_bptt should be 0 (full) or >= 3 so temporal losses/discriminator have a triplet.")
        if args.freeze_spatial < 0 or args.freeze_pre_temporal < 0:
            ap.error("freeze step counts must be >= 0.")
        if args.lr_post_mult <= 0:
            ap.error("--lr_post_mult must be > 0.")
    elif args.freeze_spatial or args.freeze_pre_temporal or args.lr_post_mult != 1.0:
        ap.error("--freeze_spatial/--freeze_pre_temporal/--lr_post_mult require --causal_post.")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    scaler_G = torch.cuda.amp.GradScaler(enabled=args.amp)
    scaler_D = torch.cuda.amp.GradScaler(enabled=args.amp)

    from vsr_data_paired import PairedVSRSeqDataset, ValVSRSequenceLoader
    if args.host=="local":
        train_hr_root = f"{args.data_root}/{args.dataset}/HR"
        train_lr_root = f"{args.data_root}/{args.dataset}/LR"
        val_hr_root = f"{args.data_root}/{args.dataset}/valHR"
        val_lr_root = f"{args.data_root}/{args.dataset}/valLR"
    else:
        train_hr_root=f"/content/dataset/HR"
        train_lr_root=f"/content/dataset/LR"
        val_hr_root=f"/content/dataset/valHR"
        val_lr_root=f"/content/dataset/valLR"

    train_ds = PairedVSRSeqDataset(
        train_lr_root,
        train_hr_root,
        scale=args.scale,
        hr_crop=args.hr_crop,
        T=args.T,
        color_aug=args.color_aug,
        output_unroll=(args.causal_unroll if args.causal_post else 1))
    val_ds = ValVSRSequenceLoader(
        val_lr_root,
        val_hr_root,
        scale=args.scale,
        seq_len=args.seq_len)

    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=1, pin_memory=True)

    if args.temporal_mode == "propagation":
        G = PropVSRNet(
            scale=args.scale,
            n_feats=args.n_feats,
            n_resblocks=args.n_resblocks,
            T=args.T,
            causal_post=args.causal_post,
            causal_post_blocks=args.causal_post_blocks,
        ).to(device)
        if args.causal_post:
            print(
                f"[arch] PropVSR + causal post-trunk refiner | "
                f"post_blocks={args.causal_post_blocks}"
            )
    else:
        lr_train_crop = args.hr_crop // args.scale
        G = VSRNet(scale=args.scale, n_feats=args.n_feats, n_resblocks=args.n_resblocks, align_feats=args.align_feats, temporal_mode=args.temporal_mode, T=args.T, lr_train_crop=lr_train_crop).to(device)
    D = PatchDiscriminator(in_ch=3, base=args.D_base, n_layers=args.D_layers, spectral=True).to(device)
    Dt = PatchDiscriminator(in_ch=9, base=args.D_base, n_layers=args.D_layers, spectral=True).to(device)

    recon_loss = CompositeLoss(l_pix=args.l_pix, l_grad=args.l_grad, l_freq=args.l_freq, l_perc=args.l_perc, pixel_mode='l1', freq_cutoff=args.freq_cutoff).to(device)
    temp_loss = TemporalWarpConsistencyLoss(scale=args.scale).to(device)
    hf_temp_delta_loss = GTTemporalHighFreqDeltaLoss().to(device)

    # Preserve legacy optimizer layout unless a distinct post-refiner LR is requested,
    # which keeps old resume checkpoints loadable by default.
    if args.causal_post and args.lr_post_mult != 1.0:
        post_params = list(G.post_refine.parameters())
        post_ids = {id(p) for p in post_params}
        base_params = [p for p in G.parameters() if id(p) not in post_ids]
        opt_G = torch.optim.AdamW([
            {'params': base_params + list(temp_loss.parameters()), 'lr': args.lr_G},
            {'params': post_params, 'lr': args.lr_G * args.lr_post_mult},
        ], weight_decay=args.wd, betas=(0.9, 0.99))
    else:
        opt_G = torch.optim.AdamW(
            list(G.parameters()) + list(temp_loss.parameters()),
            lr=args.lr_G, weight_decay=args.wd, betas=(0.9, 0.99))
    opt_D = torch.optim.AdamW(D.parameters(), lr=args.lr_D, weight_decay=args.wd, betas=(0.9, 0.99))
    opt_Dt = torch.optim.AdamW(Dt.parameters(), lr=args.lr_D, weight_decay=args.wd, betas=(0.9, 0.99))
    sched_G = torch.optim.lr_scheduler.CosineAnnealingLR(opt_G, T_max=args.steps)
    sched_D = torch.optim.lr_scheduler.CosineAnnealingLR(opt_D, T_max=args.steps)
    sched_Dt = torch.optim.lr_scheduler.CosineAnnealingLR(opt_Dt, T_max=args.steps)

    lpips_metric = LPIPSWrapper(device=device) if args.lpips else None

    # Resume or Pretrain
    start_step = 0
    best_psnr = -1e9
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        G.load_state_dict(ckpt['G'])
        Dt.load_state_dict(ckpt['Dt'])
        opt_G.load_state_dict(ckpt['opt_G'])
        opt_Dt.load_state_dict(ckpt['opt_Dt'])
        sched_G.load_state_dict(ckpt['sched_G'])
        sched_Dt.load_state_dict(ckpt['sched_Dt'])
        if 'scaler_G' in ckpt: scaler_G.load_state_dict(ckpt['scaler_G'])
        if 'scaler_D' in ckpt: scaler_D.load_state_dict(ckpt['scaler_D'])
        if 'D' in ckpt: D.load_state_dict(ckpt['D'])
        if 'opt_D' in ckpt: opt_D.load_state_dict(ckpt['opt_D'])
        if 'sched_D' in ckpt: sched_D.load_state_dict(ckpt['sched_D'])
        start_step = int(ckpt.get('step', 0))
        best_psnr = float(ckpt.get('val_psnr', -1e9))
        print(f'Resumed @ step {start_step}')
        old_cfg = ckpt.get('train_config', {}) if isinstance(ckpt, dict) else {}
        old_dt_mode = old_cfg.get('temporal_disc_mode', 'rgb')
        if old_dt_mode != args.temporal_disc_mode:
            print(
                f'[warn] Dt input mode changed on resume: {old_dt_mode} -> {args.temporal_disc_mode}. '
                'Existing Dt weights/optimizer state will load, but their input semantics changed; '
                'for the cleanest ablation prefer starting a new experiment from --pretrained.'
            )
        if args.distill:
            print('[distill-init] --resume supplied; --distill is ignored because resume restores an exact training state.')
    else:
        if args.pretrained:
            distill_init_info = None
            if args.distill:
                distill_init_info = smart_depth_remap_pretrained(G, args.pretrained)
                if distill_init_info.get("applied"):
                    tb = distill_init_info["teacher_blocks"]
                    sb = distill_init_info["student_blocks"]
                    print(f"[distill-init] smart depth remap applied: {tb} -> {sb} trunk blocks")
                    print(f"[distill-init] trunk map: {distill_init_info['depth_map']}")
                    print(
                        f"[distill-init] missing={len(distill_init_info['missing'])} "
                        f"unexpected={len(distill_init_info['unexpected'])}"
                    )
                else:
                    print(
                        "[distill-init] smart remap not applied: "
                        f"{distill_init_info.get('reason', 'unknown reason')} "
                        f"(teacher={distill_init_info.get('teacher_blocks')}, "
                        f"student={distill_init_info.get('student_blocks')}); "
                        "falling back to normal pretrained loading."
                    )
                    load_pretrained_G_flex(G, args.pretrained, device)
            else:
                load_pretrained_G_flex(G, args.pretrained, device)

            if args.load_pretrained_D:
                if args.temporal_disc_mode == 'delta':
                    print('[warn] Loading pretrained Dt weights while --temporal_disc_mode=delta. Shapes are compatible, but Dt input semantics changed from RGB triplets.')
                load_pretrained_discriminators(D, Dt, args.pretrained, device)

    rename_old_expfolder(args.exp_name)
    ckpt_dir = f"checkpoints/{args.exp_name}"
    os.makedirs(ckpt_dir, exist_ok=True)

    log_path = os.path.join(ckpt_dir, "training_log.txt")
    log_file = open(log_path, "a", buffering=1)
    sys.stdout = TeeLogger(sys.stdout, log_file)
    sys.stderr = TeeLogger(sys.stderr, log_file)

    print(f"[log] saving training output to {log_path}")
    log_resolved_args(args)
    if args.causal_post:
        active_bptt = args.causal_unroll if args.causal_bptt == 0 else args.causal_bptt
        print(f'[temporal] causal_unroll={args.causal_unroll} | bptt={active_bptt} | burn_in={args.causal_unroll-active_bptt}')
        print(f'[temporal] Dt mode={args.temporal_disc_mode} | l_hf_temp_delta={args.l_hf_temp_delta:g}')
        print(f'[temporal] freeze spatial={args.freeze_spatial} steps | freeze pre-temporal={args.freeze_pre_temporal} steps | post LR x{args.lr_post_mult:g}')

    t0 = time.time()
    G.train(); D.train()
    train_iter = iter(train_dl)
    epoch = 1
    iters_per_epoch = len(train_dl)

    for step in range(start_step+1, args.steps+1):
        try:
            lr_stack, hr_stack = next(train_iter)
        except StopIteration:
            epoch += 1
            train_iter = iter(train_dl)
            lr_stack, hr_stack = next(train_iter)

        lr_stack = [x.to(device, non_blocking=True) for x in lr_stack]
        hr_stack = [x.to(device, non_blocking=True) for x in hr_stack]

        # Active BPTT tail is also the portion used for temporal supervision.
        if args.causal_post:
            active_len = args.causal_unroll if args.causal_bptt == 0 else args.causal_bptt
            active_start_cfg = args.causal_unroll - active_len
            r = args.T // 2
            gt_all = [hr_stack[r + i] for i in range(args.causal_unroll)]
            gt_active_cfg = gt_all[active_start_cfg:]
            center_cfg = len(gt_active_cfg) // 2
            hr_center = gt_active_cfg[center_cfg]
        else:
            c0 = len(hr_stack) // 2
            hr_center = hr_stack[c0]

        # ---------------- Train spatial D ----------------
        set_requires_grad(D, True)
        set_requires_grad(Dt, True)
        set_requires_grad(G, False)

        opt_D.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=args.amp):
            sr_seq_d, gt_seq_d, lr_centers_d, active_start_d = _training_sequences(
                G, lr_stack, hr_stack, args
            )
            sr_active_d = sr_seq_d[active_start_d:]
            gt_active_d = gt_seq_d[active_start_d:]
            center_d = len(sr_active_d) // 2
            sr_center_d = sr_active_d[center_d]
            hr_center_d = gt_active_d[center_d]

            real_logits, _ = D(hr_center_d, return_feats=True)
            fake_logits, _ = D(sr_center_d.detach(), return_feats=True)
            loss_D = d_hinge(real_logits.mean(dim=(2,3)), fake_logits.mean(dim=(2,3)))

        scaler_D.scale(loss_D).backward()
        scaler_D.unscale_(opt_D)
        if args.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(D.parameters(), args.grad_clip)
        scaler_D.step(opt_D)

        # ---------------- Train temporal Dt ----------------
        opt_Dt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=args.amp):
            real_temp_d = _temporal_disc_batch(gt_active_d, args.temporal_disc_mode)
            fake_temp_d = _temporal_disc_batch([x.detach() for x in sr_active_d], args.temporal_disc_mode)
            rlog_t, _ = Dt(real_temp_d, return_feats=True)
            flog_t, _ = Dt(fake_temp_d, return_feats=True)
            loss_Dt = d_hinge(rlog_t.mean(dim=(2,3)), flog_t.mean(dim=(2,3)))

        scaler_D.scale(loss_Dt).backward()
        scaler_D.unscale_(opt_Dt)
        if args.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(Dt.parameters(), args.grad_clip)
        scaler_D.step(opt_Dt)
        scaler_D.update()

        # ---------------- Train G ----------------
        set_requires_grad(D, False)
        set_requires_grad(Dt, False)
        freeze_pre_now, freeze_spatial_now = _apply_generator_freeze_policy(G, step, args, start_step)

        if args.causal_post:
            if step == start_step + 1 and (freeze_pre_now or freeze_spatial_now):
                print(f'[freeze] step {step} | pre-temporal={freeze_pre_now} | spatial={freeze_spatial_now} | post_refine=trainable')
            if args.freeze_pre_temporal > 0 and step == start_step + args.freeze_pre_temporal + 1:
                print(f'[freeze] step {step} | pre-temporal unfrozen')
            if args.freeze_spatial > 0 and step == start_step + args.freeze_spatial + 1:
                print(f'[freeze] step {step} | spatial trunk/ups/tail unfrozen')

        opt_G.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=args.amp):
            sr_seq, gt_seq, lr_centers, active_start = _training_sequences(
                G, lr_stack, hr_stack, args
            )
            sr_active = sr_seq[active_start:]
            gt_active = gt_seq[active_start:]
            lr_active = lr_centers[active_start:]
            center_i = len(sr_active) // 2
            sr_center = sr_active[center_i]
            hr_center = gt_active[center_i]

            # Keep the expensive composite reconstruction objective on one
            # representative output, while temporal losses supervise the full
            # active recurrent tail.
            rec = recon_loss(sr_center.clamp(0,1), hr_center)

            if args.l_temp > 0 and len(sr_active) >= 3:
                ti = center_i
                # Ensure a valid interior triplet (for even active lengths use a
                # central interior index rather than the last frame).
                ti = max(1, min(ti, len(sr_active) - 2))
                temp = temp_loss(
                    sr_active[ti], sr_active[ti - 1], sr_active[ti + 1],
                    lr_active[ti], lr_active[ti - 1], lr_active[ti + 1]
                )
            else:
                temp = torch.tensor(0.0, device=device)

            if args.l_hf_temp_delta > 0 and len(sr_active) >= 2:
                hf_temp_delta = hf_temp_delta_loss(sr_active, gt_active)
            else:
                hf_temp_delta = torch.tensor(0.0, device=device)

            with torch.no_grad():
                _, real_feats_g = D(hr_center, return_feats=True)
            fake_logits, fake_feats = D(sr_center, return_feats=True)

            adv_w = ramp(args.adv_weight, step, args.adv_warmup)
            adv_raw = g_hinge(fake_logits.mean(dim=(2,3)))
            adv = adv_raw * adv_w
            fm = feature_matching(real_feats_g, fake_feats) * args.fm_weight

            if len(sr_active) >= 3:
                real_temp_g = _temporal_disc_batch(gt_active, args.temporal_disc_mode)
                fake_temp_g = _temporal_disc_batch(sr_active, args.temporal_disc_mode)
                with torch.no_grad():
                    _, real_feat_t = Dt(real_temp_g, return_feats=True)
                fake_log_t, fake_feat_t = Dt(fake_temp_g, return_feats=True)

                adv_w_t = ramp(args.adv_weight_t, step, args.adv_warmup)
                adv_t_raw = g_hinge(fake_log_t.mean(dim=(2,3)))
                adv_t = adv_t_raw * adv_w_t
                fm_t = feature_matching(real_feat_t, fake_feat_t) * args.fm_weight_t
            else:
                fm_t = torch.tensor(0.0, device=device)
                adv_t = torch.tensor(0.0, device=device)

            loss_G = (
                rec
                + temp * args.l_temp
                + hf_temp_delta * args.l_hf_temp_delta
                + fm + adv + fm_t + adv_t
            )

        scaler_G.scale(loss_G).backward()
        scaler_G.unscale_(opt_G)
        if args.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(G.parameters(), args.grad_clip)
        scaler_G.step(opt_G)
        scaler_G.update()

        sched_G.step(); sched_D.step(); sched_Dt.step()

        if step % args.print_every == 0:
            dt = time.time() - t0
            iter_in_epoch = ((step - 1) % iters_per_epoch) + 1
            lr_groups = sched_G.get_last_lr()
            lr_msg = f"lrG {lr_groups[0]:.2e}"
            if len(lr_groups) > 1:
                lr_msg += f" lrPost {lr_groups[1]:.2e}"
            print(f"[{step:6d}/{args.steps}] | epoch {epoch:04d} ({iter_in_epoch:05d}/{iters_per_epoch:05d}) | rec {rec.item():.3f} temp {temp.item():.3f} hfΔ {hf_temp_delta.item():.3f} fm {fm.item():.3f} adv {adv.item():.6e} | lossD {loss_D.item():.4f} lossDt {loss_Dt.item():.4f} | {lr_msg} lrD {sched_D.get_last_lr()[0]:.2e} | {dt/args.print_every:.3f}s/it")
            t0 = time.time()

        if step % args.val_every == 0:
            args.val_save_dir = f"checkpoints/{args.exp_name}/val_vis_vsr"
            if (args.val_save_dir is not None) and (step % args.val_save_every == 0):
                os.makedirs(args.val_save_dir, exist_ok=True)
            v_psnr, v_ssim, v_lpips = validate(G, val_dl, device, save_root=args.val_save_dir, step=step, scale=args.scale, lpips_metric=lpips_metric, T=args.T, val_crop=args.val_crop, val_max_save=args.val_max_save)
            msg = f"[VAL] step {step} | PSNR {v_psnr:.2f} dB | SSIM {v_ssim:.4f}"
            if v_lpips is not None: msg += f" | LPIPS {v_lpips:.4f}"
            print(msg)
            ckpt_path = f"checkpoints/{args.exp_name}/vsr_ckpt_step{step:07d}.pt"
            save_ckpt({
                'G': G.state_dict(),
                'D': D.state_dict(),
                'Dt': Dt.state_dict(),

                'opt_G': opt_G.state_dict(),
                'opt_D': opt_D.state_dict(),
                'opt_Dt': opt_Dt.state_dict(),

                'sched_G': sched_G.state_dict(),
                'sched_D': sched_D.state_dict(),
                'sched_Dt': sched_Dt.state_dict(),

                'scaler_G': scaler_G.state_dict(),
                'scaler_D': scaler_D.state_dict(),

                'step': step,
                'val_psnr': v_psnr,
                'val_ssim': v_ssim,
                'train_config': vars(args)
            }, ckpt_path)

    torch.save({'model': G.state_dict()}, f"checkpoints/{args.exp_name}/vsr_G_final.pt")

if __name__ == '__main__':
    main()
