"""The SISR GAN update shared by the paired and HR-only trainers, plus the
optimizer/scheduler setup and full-state checkpoint (de)serialization they share."""
from dataclasses import dataclass

import torch

from ...common.checkpoint import save_ckpt
from ...common.runtime import grad_scaler, train_autocast
from ...common.train_utils import ramp
from ...losses import d_hinge, feature_matching, g_hinge


@dataclass
class GANOptim:
    opt_G: torch.optim.Optimizer
    opt_D: torch.optim.Optimizer
    sched_G: object
    sched_D: object
    scaler_G: object
    scaler_D: object


def make_gan_optim(G, D, args) -> GANOptim:
    opt_G = torch.optim.AdamW(G.parameters(), lr=args.lr_G, weight_decay=args.wd, betas=(0.9, 0.99))
    opt_D = torch.optim.AdamW(D.parameters(), lr=args.lr_D, weight_decay=0.0, betas=(0.9, 0.99))
    return GANOptim(
        opt_G=opt_G,
        opt_D=opt_D,
        sched_G=torch.optim.lr_scheduler.CosineAnnealingLR(opt_G, T_max=args.steps, eta_min=args.lr_G * 0.1),
        sched_D=torch.optim.lr_scheduler.CosineAnnealingLR(opt_D, T_max=args.steps, eta_min=args.lr_D * 0.1),
        scaler_G=grad_scaler(True),
        scaler_D=grad_scaler(True),
    )


def gan_step(G, D, lr_img, hr_img, rec_loss, o: GANOptim, step: int, *, adv_weight: float,
             adv_warmup: int, fm_weight: float) -> dict:
    """One hinge-GAN iteration: D update, then G update (rec + adv + feature matching)."""
    # 1) Update D (hinge)
    with train_autocast(True):
        with torch.no_grad():
            fake = G(lr_img)  # do NOT clamp before loss
        real_logits, _ = D(hr_img, return_feats=True)
        fake_logits, _ = D(fake.detach(), return_feats=True)
        loss_D = d_hinge(real_logits, fake_logits)

    o.opt_D.zero_grad(set_to_none=True)
    o.scaler_D.scale(loss_D).backward()
    o.scaler_D.unscale_(o.opt_D)
    torch.nn.utils.clip_grad_norm_(D.parameters(), max_norm=1.0)
    o.scaler_D.step(o.opt_D)
    o.scaler_D.update()
    o.sched_D.step()

    # 2) Update G (rec + adv + FM)
    with train_autocast(True):
        fake = G(lr_img)  # forward again after D step
        loss_rec = rec_loss(fake, hr_img)
        fake_logits, fake_feats = D(fake, return_feats=True)
        loss_adv = g_hinge(fake_logits)
        # Feature matching (recompute real feats under current D)
        _, real_feats = D(hr_img, return_feats=True)
        loss_fm = feature_matching(real_feats, fake_feats)
        adv_w = ramp(adv_weight, step, adv_warmup)
        loss_G = loss_rec + adv_w * loss_adv + fm_weight * loss_fm

    o.opt_G.zero_grad(set_to_none=True)
    o.scaler_G.scale(loss_G).backward()
    o.scaler_G.unscale_(o.opt_G)
    torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=1.0)
    o.scaler_G.step(o.opt_G)
    o.scaler_G.update()
    o.sched_G.step()

    return dict(fake=fake, loss_D=loss_D, loss_G=loss_G, loss_rec=loss_rec, loss_adv=loss_adv,
                loss_fm=loss_fm, adv_w=adv_w)


def save_gan_state(path: str, G, D, o: GANOptim, step: int, **extra):
    state = {
        "G": G.state_dict(),
        "D": D.state_dict(),
        "opt_G": o.opt_G.state_dict(),
        "opt_D": o.opt_D.state_dict(),
        "sched_G": o.sched_G.state_dict(),
        "sched_D": o.sched_D.state_dict(),
        "scaler_G": o.scaler_G.state_dict(),
        "scaler_D": o.scaler_D.state_dict(),
        "step": step,
    }
    if hasattr(G, "arch_config"):
        state["arch"] = G.arch_config()
    state.update(extra)
    save_ckpt(state, path)


def load_gan_state(path: str, G, D, o: GANOptim, device) -> int:
    """Restore an exact training state; returns the step to continue from."""
    ckpt = torch.load(path, map_location=device)
    G.load_state_dict(ckpt["G"])
    D.load_state_dict(ckpt["D"])
    o.opt_G.load_state_dict(ckpt["opt_G"])
    o.opt_D.load_state_dict(ckpt["opt_D"])
    o.sched_G.load_state_dict(ckpt["sched_G"])
    o.sched_D.load_state_dict(ckpt["sched_D"])
    if "scaler_G" in ckpt:
        o.scaler_G.load_state_dict(ckpt["scaler_G"])
    if "scaler_D" in ckpt:
        o.scaler_D.load_state_dict(ckpt["scaler_D"])
    return int(ckpt.get("step", 0))
