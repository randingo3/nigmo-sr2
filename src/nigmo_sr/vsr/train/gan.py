"""VSR GAN training: VSRNet (offset_attn / stack_only), PropVSR, and PropVSR with
the causal post-trunk refiner (truncated-BPTT unrolls + temporal discriminator).

    nigmo-train-vsr gan --config configs/vsr/vsrnet_offset_attn_gan.yaml --exp_name X --dataset Y
    nigmo-train-vsr gan --config configs/vsr/propvsr_hronly_gan.yaml --exp_name X --dataset Y   (HR only)
"""
import os
import shutil
import time

import torch
from torch.utils.data import DataLoader

from ...common.checkpoint import save_ckpt, save_generator
from ...common.config import parse_with_config
from ...common.experiment import start_experiment
from ...common.paths import dataset_dirs
from ...common.runtime import grad_scaler, scaler_step_and_update, train_autocast
from ...common.train_utils import ModelEMA, ramp, set_requires_grad
from ...discriminators import build_discriminator
from ...losses import CompositeLoss, GTTemporalHighFreqDeltaLoss, TemporalWarpConsistencyLoss
from ...losses import d_hinge, feature_matching, g_hinge
from ..archs import PropVSRNet, VSRNet
from ..data import HROnlyVSRSeqDataset, HROnlyVSRValDataset, PairedVSRSeqDataset, ValVSRSequenceLoader
from ..degradation import training_presets_path
from ..distill.remap import smart_depth_remap_pretrained
from .args import build_gan_parser, validate_gan_args
from .init_weights import load_pretrained_discriminators, load_pretrained_G_flex
from .temporal import _apply_generator_freeze_policy, _temporal_disc_batch, _training_sequences
from .validate import validate


def _disc_in_channels(sd):
    """Return input channel count of a PatchDiscriminator state dict, or None."""
    if not isinstance(sd, dict):
        return None
    for k in ("blocks.0.0.weight_orig", "blocks.0.0.weight"):
        t = sd.get(k)
        if isinstance(t, torch.Tensor) and t.ndim == 4:
            return int(t.shape[1])
    return None


def _load_discriminators_resume(ckpt, D, Dt, opt_D, opt_Dt, sched_D, sched_Dt):
    """Restore spatial D and temporal Dt states, handling legacy 9-ch 'D' checkpoints."""
    d_sd = ckpt.get("D")
    dt_sd = ckpt.get("Dt")
    if d_sd is not None and dt_sd is None and _disc_in_channels(d_sd) == 9:
        Dt.load_state_dict(d_sd)
        if "opt_D" in ckpt:
            opt_Dt.load_state_dict(ckpt["opt_D"])
        if "sched_D" in ckpt:
            sched_Dt.load_state_dict(ckpt["sched_D"])
        print("[resume] legacy 9-ch 'D' checkpoint mapped to temporal Dt; spatial D initialized fresh.")
        return

    if d_sd is not None:
        D.load_state_dict(d_sd)
        if "opt_D" in ckpt:
            opt_D.load_state_dict(ckpt["opt_D"])
        if "sched_D" in ckpt:
            sched_D.load_state_dict(ckpt["sched_D"])
    if dt_sd is not None:
        Dt.load_state_dict(dt_sd)
        if "opt_Dt" in ckpt:
            opt_Dt.load_state_dict(ckpt["opt_Dt"])
        if "sched_Dt" in ckpt:
            sched_Dt.load_state_dict(ckpt["sched_Dt"])


def _load_opt_G_compat(opt_G, opt_sd, n_g_params: int, n_tl_params: int):
    """Load opt_G state, tolerating legacy checkpoints saved without temp_loss params."""
    try:
        opt_G.load_state_dict(opt_sd)
        return
    except ValueError:
        saved_groups = opt_sd.get("param_groups", [])
        if (
            len(saved_groups) == 1
            and len(opt_G.param_groups) == 1
            and len(saved_groups[0].get("params", [])) == n_g_params
            and len(opt_G.param_groups[0]["params"]) == n_g_params + n_tl_params
        ):
            patched = {
                "state": dict(opt_sd.get("state", {})),
                "param_groups": [
                    {**saved_groups[0], "params": list(saved_groups[0]["params"]) + list(range(n_g_params, n_g_params + n_tl_params))}
                ],
            }
            opt_G.load_state_dict(patched)
            print("[resume] opt_G predates temp_loss params; restored G optimizer state and initialized temp_loss fresh.")
            return
        raise


def _save_lr_window(lr_stack, hr_stack, out_dir, step):
    """First sample of a batch: LR frames (top, upscaled) over HR frames (bottom)."""
    import torch.nn.functional as F
    from ...common.visualize import save_grid
    lr = torch.stack([x[0] for x in lr_stack])
    hr = torch.stack([x[0] for x in hr_stack])
    lr_up = F.interpolate(lr, size=hr.shape[-2:], mode="nearest")
    save_grid(torch.cat([lr_up, hr]), os.path.join(out_dir, f"lr_hr_window_step{step:06d}.png"), nrow=len(lr_stack))
    print(f"[hr-only] saved first LR/HR window to {out_dir}")


def main(argv=None):
    ap = build_gan_parser()
    args = parse_with_config(ap, argv)
    validate_gan_args(ap, args)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    scaler_G = grad_scaler(args.amp)
    scaler_D = grad_scaler(args.amp)

    dirs = dataset_dirs(args.host, args.data_root, args.dataset, args.colab_root)
    train_hr_root, train_lr_root, val_hr_root, val_lr_root = dirs.hr, dirs.lr, dirs.val_hr, dirs.val_lr

    output_unroll = args.causal_unroll if args.causal_post else 1
    val_dl_degraded = None
    if args.hr_only:
        # LR synthesized from HR clips by the video degradation presets (parameters sampled per clip).
        train_ds = HROnlyVSRSeqDataset(
            train_hr_root, scale=args.scale, hr_crop=args.hr_crop, T=args.T, output_unroll=output_unroll,
            color_aug=args.color_aug, hflip_prob=args.hflip_prob, lr_degrade_prob=args.lr_degrade_prob,
            degrade_pad_hr=args.degrade_pad_hr, preset_name=args.degrade_preset)
        val_kw = dict(scale=args.scale, seq_len=args.seq_len, val_crop=args.val_crop, seed=args.val_degrade_seed,
                      preset_name=args.degrade_preset, degrade_pad_hr=args.degrade_pad_hr)
        val_ds = HROnlyVSRValDataset(val_hr_root, degrade=False, **val_kw)
        if args.val_degrade_prob > 0:
            val_dl_degraded = DataLoader(HROnlyVSRValDataset(val_hr_root, degrade=True, **val_kw),
                                         batch_size=1, shuffle=False, num_workers=1, pin_memory=True)
    else:
        train_ds = PairedVSRSeqDataset(
            train_lr_root,
            train_hr_root,
            scale=args.scale,
            hr_crop=args.hr_crop,
            T=args.T,
            color_aug=args.color_aug,
            output_unroll=output_unroll)
        val_ds = ValVSRSequenceLoader(
            val_lr_root,
            val_hr_root,
            scale=args.scale,
            seq_len=args.seq_len)

    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True,
                          persistent_workers=args.hr_only and args.num_workers > 0)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=1, pin_memory=True)

    resume_ckpt = None
    if args.resume and os.path.isfile(args.resume):
        resume_ckpt = torch.load(args.resume, map_location=device)

    if args.temporal_mode == "propagation":
        if args.flow_units is not None:
            flow_units = args.flow_units
        elif resume_ckpt is not None:
            resume_arch = resume_ckpt.get('arch', {}) if isinstance(resume_ckpt, dict) else {}
            flow_units = resume_arch.get('flow_units', 'normalized')
            if 'flow_units' not in resume_arch:
                print("[resume] legacy PropVSR checkpoint without arch.flow_units; using flow_units='normalized'")
        else:
            flow_units = "pixels"
        G = PropVSRNet(
            scale=args.scale,
            n_feats=args.n_feats,
            n_resblocks=args.n_resblocks,
            T=args.T,
            causal_post=args.causal_post,
            causal_post_blocks=args.causal_post_blocks,
            flow_units=flow_units,
            flow_type=args.flow_type,
            global_residual=args.global_residual,
            causal_occlusion=args.causal_occlusion,
        ).to(device)
        if args.causal_post:
            print(
                f"[arch] PropVSR + causal post-trunk refiner | "
                f"post_blocks={args.causal_post_blocks} | flow={args.flow_type}/{flow_units} | "
                f"occlusion={args.causal_occlusion}"
            )
    else:
        lr_train_crop = args.hr_crop // args.scale
        G = VSRNet(
            scale=args.scale,
            n_feats=args.n_feats,
            n_resblocks=args.n_resblocks,
            align_feats=args.align_feats,
            temporal_mode=args.temporal_mode,
            T=args.T,
            lr_train_crop=lr_train_crop,
            align_type=args.flow_type,
            global_residual=args.global_residual,
        ).to(device)
    D = build_discriminator(args.D_type, in_ch=3, base=args.D_base, n_layers=args.D_layers, spectral=True).to(device)
    Dt = build_discriminator(args.D_type, in_ch=9, base=args.D_base, n_layers=args.D_layers, spectral=True).to(device)
    ema = ModelEMA(G, decay=args.ema_decay) if getattr(args, "ema_decay", 0.0) > 0 else None

    recon_loss = CompositeLoss(l_pix=args.l_pix, l_grad=args.l_grad, l_freq=args.l_freq, l_perc=args.l_perc,
                               pixel_mode='l1', freq_cutoff=args.freq_cutoff, variant="vsr").to(device)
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

    lpips_metric = None
    if args.lpips:
        from ...metrics.lpips import LPIPSWrapper
        lpips_metric = LPIPSWrapper(device=device)

    # Resume or Pretrain
    start_step = 0
    if resume_ckpt is not None:
        ckpt = resume_ckpt
        G.load_state_dict(ckpt['G'])
        if 'temp_loss' in ckpt:
            temp_loss.load_state_dict(ckpt['temp_loss'])
        _load_opt_G_compat(opt_G, ckpt['opt_G'], len(list(G.parameters())), len(list(temp_loss.parameters())))
        sched_G.load_state_dict(ckpt['sched_G'])
        _load_discriminators_resume(ckpt, D, Dt, opt_D, opt_Dt, sched_D, sched_Dt)
        if 'scaler_G' in ckpt: scaler_G.load_state_dict(ckpt['scaler_G'])
        if 'scaler_D' in ckpt: scaler_D.load_state_dict(ckpt['scaler_D'])
        if ema is not None:
            if 'G_ema' in ckpt:
                ema.load_state_dict(ckpt['G_ema'])
            else:
                ema.sync_from(G)
        start_step = int(ckpt.get('step', 0))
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
            if ema is not None:
                ema.sync_from(G)

    # Archives an existing run folder only for fresh runs (not --resume).
    ckpt_dir = start_experiment(args, log_name="training_log.txt")
    if args.hr_only:
        # Snapshot the degradation presets this run trains with.
        shutil.copy(training_presets_path(), os.path.join(ckpt_dir, "video_degrade_presets.py"))
        print(f"[hr-only] {len(train_ds)} training windows from {len(train_ds.seqs)} HR sequences | "
              f"preset={args.degrade_preset or 'random per clip'} | degrade p={args.lr_degrade_prob:g} | "
              f"pad={args.degrade_pad_hr}")
    if args.causal_post:
        active_bptt = args.causal_unroll if args.causal_bptt == 0 else args.causal_bptt
        print(f'[temporal] causal_unroll={args.causal_unroll} | bptt={active_bptt} | burn_in={args.causal_unroll-active_bptt}')
        print(f'[temporal] Dt mode={args.temporal_disc_mode} | l_hf_temp_delta={args.l_hf_temp_delta:g}')
        print(f'[temporal] freeze spatial={args.freeze_spatial} steps | freeze pre-temporal={args.freeze_pre_temporal} steps | post LR x{args.lr_post_mult:g}')

    t0 = time.time()
    G.train(); D.train(); Dt.train()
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

        if args.hr_only and args.save_lr_augs and step == start_step + 1:
            _save_lr_window(lr_stack, hr_stack, os.path.join(ckpt_dir, "LRaugs"), step)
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

        # ---------------- Single Generator forward pass (reused for D, Dt, and G) ----------------
        freeze_pre_now, freeze_spatial_now = _apply_generator_freeze_policy(G, step, args, start_step)

        if args.causal_post:
            if step == start_step + 1 and (freeze_pre_now or freeze_spatial_now):
                print(f'[freeze] step {step} | pre-temporal={freeze_pre_now} | spatial={freeze_spatial_now} | post_refine=trainable')
            if args.freeze_pre_temporal > 0 and step == start_step + args.freeze_pre_temporal + 1:
                print(f'[freeze] step {step} | pre-temporal unfrozen')
            if args.freeze_spatial > 0 and step == start_step + args.freeze_spatial + 1:
                print(f'[freeze] step {step} | spatial trunk/ups/tail unfrozen')

        with train_autocast(args.amp):
            sr_seq, gt_seq, lr_centers, active_start = _training_sequences(
                G, lr_stack, hr_stack, args
            )
            sr_active = sr_seq[active_start:]
            gt_active = gt_seq[active_start:]
            lr_active = lr_centers[active_start:]
            center_i = len(sr_active) // 2
            sr_center = sr_active[center_i]
            hr_center = gt_active[center_i]

        # ---------------- Train spatial D ----------------
        set_requires_grad(D, True)
        set_requires_grad(Dt, True)

        scale_d_before = scaler_D.get_scale() if scaler_D.is_enabled() else None
        opt_D.zero_grad(set_to_none=True)
        with train_autocast(args.amp):
            real_logits, _ = D(hr_center, return_feats=True)
            fake_logits, _ = D(sr_center.detach(), return_feats=True)
            loss_D = d_hinge(real_logits, fake_logits)

        scaler_D.scale(loss_D).backward()
        scaler_D.unscale_(opt_D)
        if args.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(D.parameters(), args.grad_clip)
        scaler_D.step(opt_D)

        # ---------------- Train temporal Dt ----------------
        opt_Dt.zero_grad(set_to_none=True)
        with train_autocast(args.amp):
            real_temp_d = _temporal_disc_batch(gt_active, args.temporal_disc_mode)
            fake_temp_d = _temporal_disc_batch([x.detach() for x in sr_active], args.temporal_disc_mode)
            rlog_t, _ = Dt(real_temp_d, return_feats=True)
            flog_t, _ = Dt(fake_temp_d, return_feats=True)
            loss_Dt = d_hinge(rlog_t, flog_t)

        scaler_D.scale(loss_Dt).backward()
        scaler_D.unscale_(opt_Dt)
        if args.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(Dt.parameters(), args.grad_clip)
        scaler_D.step(opt_Dt)
        scaler_D.update()
        d_stepped = (scale_d_before is None) or (scaler_D.get_scale() >= scale_d_before)
        if d_stepped:
            sched_D.step(); sched_Dt.step()

        # ---------------- Train G ----------------
        set_requires_grad(D, False)
        set_requires_grad(Dt, False)

        opt_G.zero_grad(set_to_none=True)
        with train_autocast(args.amp):
            # Keep the expensive composite reconstruction objective on one
            # representative output, while temporal losses supervise the full
            # active recurrent tail.
            rec = recon_loss(sr_center, hr_center)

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
            adv_raw = g_hinge(fake_logits)
            adv = adv_raw * adv_w
            fm = feature_matching(real_feats_g, fake_feats) * args.fm_weight

            if len(sr_active) >= 3:
                real_temp_g = _temporal_disc_batch(gt_active, args.temporal_disc_mode)
                fake_temp_g = _temporal_disc_batch(sr_active, args.temporal_disc_mode)
                with torch.no_grad():
                    _, real_feat_t = Dt(real_temp_g, return_feats=True)
                fake_log_t, fake_feat_t = Dt(fake_temp_g, return_feats=True)

                adv_w_t = ramp(args.adv_weight_t, step, args.adv_warmup)
                adv_t_raw = g_hinge(fake_log_t)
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
        g_stepped = scaler_step_and_update(scaler_G, opt_G, sched_G)
        if ema is not None and g_stepped:
            ema.update(G)

        if step % args.print_every == 0:
            dt = time.time() - t0
            iter_in_epoch = ((step - 1) % iters_per_epoch) + 1
            lr_groups = sched_G.get_last_lr()
            lr_msg = f"lrG {lr_groups[0]:.2e}"
            if len(lr_groups) > 1:
                lr_msg += f" lrPost {lr_groups[1]:.2e}"
            print(f"[{step:6d}/{args.steps}] | epoch {epoch:04d} ({iter_in_epoch:05d}/{iters_per_epoch:05d}) | rec {rec.item():.3f} temp {temp.item():.3f} hf_delta {hf_temp_delta.item():.3f} fm {fm.item():.3f} adv {adv.item():.6e} | lossD {loss_D.item():.4f} lossDt {loss_Dt.item():.4f} | {lr_msg} lrD {sched_D.get_last_lr()[0]:.2e} | {dt/args.print_every:.3f}s/it")
            t0 = time.time()

        if step % args.val_every == 0:
            save_root = os.path.join(ckpt_dir, "val_vis_vsr") if step % args.val_save_every == 0 else None
            eval_G = ema.module if ema is not None else G
            v_psnr, v_ssim, v_lpips = validate(eval_G, val_dl, device, save_root=save_root, step=step, scale=args.scale,
                                               lpips_metric=lpips_metric, T=args.T, val_crop=args.val_crop,
                                               val_max_save=args.val_max_save)
            msg = f"[VAL{'/clean' if args.hr_only else ''}] step {step} | PSNR {v_psnr:.2f} dB | SSIM {v_ssim:.4f}"
            if v_lpips is not None: msg += f" | LPIPS {v_lpips:.4f}"
            print(msg)
            if val_dl_degraded is not None:
                d_root = os.path.join(ckpt_dir, "val_vis_vsr_degraded") if save_root else None
                d_psnr, d_ssim, d_lpips = validate(eval_G, val_dl_degraded, device, save_root=d_root, step=step,
                                                   scale=args.scale, lpips_metric=lpips_metric, T=args.T,
                                                   val_crop=args.val_crop, val_max_save=args.val_max_save)
                msg = f"[VAL/degraded] step {step} | PSNR {d_psnr:.2f} dB | SSIM {d_ssim:.4f}"
                if d_lpips is not None: msg += f" | LPIPS {d_lpips:.4f}"
                print(msg)
            ckpt_path = os.path.join(ckpt_dir, f"vsr_ckpt_step{step:07d}.pt")
            ckpt_payload = {
                'G': G.state_dict(),
                'arch': G.arch_config(),
                'D': D.state_dict(),
                'Dt': Dt.state_dict(),
                'temp_loss': temp_loss.state_dict(),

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
            }
            if ema is not None:
                ckpt_payload['G_ema'] = ema.state_dict()
            save_ckpt(ckpt_payload, ckpt_path)

    save_generator(G, os.path.join(ckpt_dir, "vsr_G_final.pt"), train_config=vars(args))
    if ema is not None:
        save_generator(ema.module, os.path.join(ckpt_dir, "vsr_G_ema_final.pt"), train_config=vars(args))



if __name__ == "__main__":
    main()
