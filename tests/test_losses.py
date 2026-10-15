"""Loss + metric numerics. SISR and VSR variants of the same-named losses differ
on purpose; these fixtures make sure a merge keeps each variant exact."""
import torch

import impl
from helpers import seed_all, seeded_fill


def _pair(seed=0, size=32, c=3):
    g = torch.Generator().manual_seed(seed)
    pred = torch.rand(2, c, size, size, generator=g)
    target = (pred + 0.1 * torch.randn(2, c, size, size, generator=g)).clamp(0, 1)
    return pred, target


def _val(t):
    return float(t)


def test_sisr_losses(fixture_store):
    pred, target = _pair()
    out = {
        "pixel_l1": _val(impl.sisr_pixel_loss("l1")(pred, target)),
        "pixel_l2": _val(impl.sisr_pixel_loss("l2")(pred, target)),
        "grad_l1": _val(impl.sisr_gradient_loss("l1")(pred, target)),
        "grad_l2": _val(impl.sisr_gradient_loss("l2")(pred, target)),
        "freq_l1": _val(impl.sisr_frequency_loss(0.25, "l1")(pred, target)),
        "freq_l2": _val(impl.sisr_frequency_loss(0.4, "l2")(pred, target)),
        "composite": _val(impl.sisr_composite(pixel_mode="l1", l_pix=1.0, l_grad=0.1, l_freq=0.05, l_perc=0.0, freq_cutoff=0.25)(pred, target)),
    }
    fixture_store.check("sisr", out)


def test_vsr_losses(fixture_store):
    pred, target = _pair(1)
    out = {
        "grad": _val(impl.vsr_gradient_loss()(pred, target)),
        "freq_l1": _val(impl.vsr_frequency_loss(0.2, "l1")(pred, target)),
        "freq_l2": _val(impl.vsr_frequency_loss(0.3, "l2")(pred, target)),
        "composite": _val(impl.vsr_composite(l_pix=0.5, l_grad=0.05, l_freq=0.05, l_perc=0.0, pixel_mode="l1", freq_cutoff=0.2)(pred, target)),
    }
    fixture_store.check("vsr", out)


def test_perceptual(fixture_store):
    seed_all(0)
    loss = seeded_fill(impl.perceptual_loss()).eval()
    pred, target = _pair(2, size=48)
    fixture_store.check("perceptual", _val(loss(pred, target)), rtol=1e-3)


def test_vsr_perceptual(fixture_store):
    seed_all(0)
    loss = seeded_fill(impl.vsr_perceptual_loss()).eval()
    pred, target = _pair(4, size=48)
    fixture_store.check("vsr_perceptual", _val(loss(pred, target)), rtol=1e-3)


def test_temporal_losses(fixture_store):
    seed_all(0)
    twc = seeded_fill(impl.temporal_warp_loss(scale=2)).eval()
    g = torch.Generator().manual_seed(5)
    sr = [torch.rand(1, 3, 32, 32, generator=g) for _ in range(3)]
    lr = [torch.rand(1, 3, 16, 16, generator=g) for _ in range(3)]
    gt = [(s + 0.05 * torch.randn(s.shape, generator=g)).clamp(0, 1) for s in sr]
    with torch.no_grad():
        warp = twc(sr[1], sr_prev=sr[0], sr_next=sr[2], lr_center=lr[1], lr_prev=lr[0], lr_next=lr[2])
        warp_prev_only = twc(sr[1], sr_prev=sr[0], lr_center=lr[1], lr_prev=lr[0])
    hf = impl.hf_delta_loss()(sr, gt)
    fixture_store.check("temporal", {"warp": _val(warp), "warp_prev_only": _val(warp_prev_only), "hf_delta": _val(hf)})


def test_adversarial_and_metrics(fixture_store):
    d_hinge, g_hinge, fm = impl.adversarial()
    psnr, ssim = impl.fidelity()
    g = torch.Generator().manual_seed(9)
    real, fake = torch.randn(4, 1, generator=g), torch.randn(4, 1, generator=g)
    feats_r = [torch.randn(2, 4, 8, 8, generator=g) for _ in range(3)]
    feats_f = [torch.randn(2, 4, 8, 8, generator=g) for _ in range(3)]
    pred, target = _pair(3)
    fixture_store.check("adv_metrics", {
        "d_hinge": _val(d_hinge(real, fake)),
        "g_hinge": _val(g_hinge(fake)),
        "fm": _val(fm(feats_r, feats_f)),
        "psnr": _val(psnr(pred, target)),
        "ssim": _val(ssim(pred, target)),
    })
