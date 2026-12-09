"""Tests for Block 3 training & loss pipeline improvements (B3-1 .. B3-5)."""
import types
import warnings

import torch

from nigmo_sr.common.checkpoint import extract_generator_state
from nigmo_sr.common.runtime import grad_scaler, scaler_step_and_update
from nigmo_sr.common.train_utils import ModelEMA
from nigmo_sr.discriminators import PatchDiscriminator
from nigmo_sr.losses import CompositeLoss, PerceptualLoss, TemporalWarpConsistencyLoss
from nigmo_sr.sisr.archs import EDSRLite
from nigmo_sr.sisr.train.gan_step import gan_step, load_gan_state, make_gan_optim, save_gan_state


def test_sisr_gan_step_runs_generator_once_and_freezes_D_for_G():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    G = EDSRLite(scale=2, n_feats=8, n_resblocks=1).to(device)
    D = PatchDiscriminator(in_ch=3, base=8, n_layers=2, spectral=True).to(device)
    o = make_gan_optim(G, D, types.SimpleNamespace(lr_G=1e-3, lr_D=1e-3, wd=0.0, steps=100))
    rec_loss = CompositeLoss(l_pix=1.0, l_grad=0.0, l_freq=0.0, l_perc=0.0, variant="sisr").to(device)

    calls = {"g": 0}
    orig_fwd = G.forward

    def counted_fwd(x):
        calls["g"] += 1
        return orig_fwd(x)

    G.forward = counted_fwd
    lr_img = torch.rand(2, 3, 16, 16, device=device)
    hr_img = torch.rand(2, 3, 32, 32, device=device)
    gan_step(G, D, lr_img, hr_img, rec_loss, o, step=1, adv_weight=1e-3, adv_warmup=10, fm_weight=1.0)
    assert calls["g"] == 1, f"Expected single G forward per GAN step, got {calls['g']}"
    # D should be left frozen at end of G update.
    assert all(not p.requires_grad for p in D.parameters())


def test_model_ema_update_checkpoint_and_legacy_resume(tmp_path):
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    G = EDSRLite(scale=2, n_feats=8, n_resblocks=1).to(device)
    D = PatchDiscriminator(in_ch=3, base=8, n_layers=2, spectral=True).to(device)
    o = make_gan_optim(G, D, types.SimpleNamespace(lr_G=1e-3, lr_D=1e-3, wd=0.0, steps=100))
    ema = ModelEMA(G, decay=0.9, warmup=False)

    # Mutate G and update EMA -> EMA moves 10% toward new G.
    orig_w = G.head.weight.detach().clone()
    with torch.no_grad():
        G.head.weight.add_(1.0)
    ema.update(G)
    expected = orig_w * 0.9 + (orig_w + 1.0) * 0.1
    assert torch.allclose(ema.module.head.weight, expected, atol=1e-5)

    # Save with EMA and reload; also test prefer_ema=True in extract_generator_state.
    p = str(tmp_path / "with_ema.pt")
    save_gan_state(p, G, D, o, step=5, ema=ema)
    obj = torch.load(p, map_location="cpu")
    assert "G_ema" in obj
    sd_raw = extract_generator_state(obj, prefer_ema=False)
    sd_ema = extract_generator_state(obj, prefer_ema=True)
    assert torch.allclose(sd_raw["head.weight"], G.head.weight.cpu())
    assert torch.allclose(sd_ema["head.weight"], ema.module.head.weight.cpu())

    ema2 = ModelEMA(G, decay=0.9, warmup=False)
    with torch.no_grad():
        ema2.module.head.weight.zero_()
    step = load_gan_state(p, G, D, o, device, ema=ema2)
    assert step == 5 and torch.allclose(ema2.module.head.weight, expected, atol=1e-5)

    # Legacy checkpoint without G_ema syncs EMA cleanly from G.
    legacy_p = str(tmp_path / "legacy.pt")
    save_gan_state(legacy_p, G, D, o, step=7, ema=None)
    ema3 = ModelEMA(G, decay=0.9, warmup=False)
    with torch.no_grad():
        ema3.module.head.weight.zero_()
    load_gan_state(legacy_p, G, D, o, device, ema=ema3)
    assert torch.allclose(ema3.module.head.weight, G.head.weight)


def test_perceptual_loss_vsr_imagenet_norm_and_vgg54():
    p_vsr = PerceptualLoss(variant="vsr", pretrained=False).eval()
    assert hasattr(p_vsr, "mean") and hasattr(p_vsr, "std")
    x = torch.rand(1, 3, 48, 48, requires_grad=True)
    y = torch.rand(1, 3, 48, 48)
    loss_vsr = p_vsr(x, y)
    assert torch.isfinite(loss_vsr) and loss_vsr.item() > 0
    loss_vsr.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    comp = CompositeLoss(l_pix=0.0, l_perc=1.0, variant="sisr", perceptual_pretrained=False, perceptual_variant="vgg54").eval()
    x2 = torch.rand(1, 3, 64, 64, requires_grad=True)
    y2 = torch.rand(1, 3, 64, 64)
    loss_54 = comp(x2, y2)
    assert torch.isfinite(loss_54) and loss_54.item() > 0
    loss_54.backward()
    assert x2.grad is not None and torch.isfinite(x2.grad).all()


def test_temporal_warp_consistency_photometric_anchor_and_occlusion_mask():
    torch.manual_seed(0)
    twc = TemporalWarpConsistencyLoss(scale=2, photo_weight=0.25, occ_alpha=10.0)
    # Identical SR frames (zero SR diff), different LR frames -> flow still gets non-zero LR photometric gradient!
    sr = torch.rand(1, 3, 32, 32)
    lr_c = torch.rand(1, 3, 16, 16)
    lr_p = torch.rand(1, 3, 16, 16)
    loss = twc(sr, sr_prev=sr, lr_center=lr_c, lr_prev=lr_p)
    loss.backward()
    flow_grad = sum(float(p.grad.abs().sum()) for p in twc.flow.parameters() if p.grad is not None)
    assert flow_grad > 0.0, "LR photometric loss must supervise internal flow even when SR frames match"

    # Occlusion masking: on a scene cut (LR frames completely different) vs identical LR frames,
    # SR warp penalty should be strongly attenuated by occ_hr.
    twc_sr_only = TemporalWarpConsistencyLoss(scale=2, photo_weight=0.0, occ_alpha=10.0)
    with torch.no_grad():
        for m in twc_sr_only.flow.net:
            if isinstance(m, torch.nn.Conv2d):
                m.weight.zero_()
                m.bias.zero_()
    sr_a = torch.zeros(1, 3, 32, 32)
    sr_b = torch.ones(1, 3, 32, 32)
    lr_same = torch.full((1, 3, 16, 16), 0.5)
    lr_cut_a = torch.zeros(1, 3, 16, 16)
    lr_cut_b = torch.ones(1, 3, 16, 16)
    with torch.no_grad():
        loss_matched = float(twc_sr_only(sr_a, sr_prev=sr_b, lr_center=lr_same, lr_prev=lr_same))
        loss_cut = float(twc_sr_only(sr_a, sr_prev=sr_b, lr_center=lr_cut_a, lr_prev=lr_cut_b))
    assert loss_cut < loss_matched * 0.01, f"Scene-cut occlusion mask did not attenuate SR loss: {loss_cut} vs {loss_matched}"


def test_scaler_step_and_update_skips_scheduler_on_overflow():
    if not torch.cuda.is_available():
        return
    p = torch.nn.Parameter(torch.ones(4, device="cuda"))
    opt = torch.optim.SGD([p], lr=0.1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
    scaler = grad_scaler(True)

    # Run through scaler.scale().backward() then inject inf grad to force GradScaler backoff.
    opt.zero_grad()
    scaler.scale((p * 1.0).sum()).backward()
    p.grad.fill_(float("inf"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stepped = scaler_step_and_update(scaler, opt, sched)
    assert stepped is False
    assert sched.last_epoch == 0
    assert not any("lr_scheduler.step()" in str(w.message) for w in caught)

    # Normal finite grad steps both opt and scheduler.
    opt.zero_grad()
    scaler.scale((p * 1.0).sum()).backward()
    stepped2 = scaler_step_and_update(scaler, opt, sched)
    assert stepped2 is True
    assert sched.last_epoch == 1
