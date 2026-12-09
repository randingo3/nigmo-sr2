"""Regression tests for critical training and inference bug fixes."""
import types

import pytest
import torch

from nigmo_sr.common.flow import flow_warp, make_base_grid, warp_with_flow
from nigmo_sr.discriminators import PatchDiscriminator
from nigmo_sr.losses import CompositeLoss, FrequencyLoss, d_hinge
from nigmo_sr.sisr.archs import EDSRLite
from nigmo_sr.sisr.train.gan_step import gan_step, make_gan_optim
from nigmo_sr.vsr.archs import PropVSRNet, VSRNet
from nigmo_sr.vsr.archs.vsrnet.align import OffsetAlign
from nigmo_sr.vsr.train.gan import _load_discriminators_resume, _load_opt_G_compat


def test_flow_grids_stay_float32_and_fp16_warp_accurate():
    # At 1920px width, float16 linspace near +/-1.0 quantizes by ~1px.
    w = 1920
    ramp = torch.linspace(0.0, 1.0, w, dtype=torch.float16).view(1, 1, 1, w).expand(1, 1, 4, w).contiguous()
    grid = make_base_grid(ramp)
    assert grid.dtype == torch.float32

    zero_flow = torch.zeros(1, 2, 4, w, dtype=torch.float16)
    warped_px = flow_warp(ramp, zero_flow, padding_mode="border")
    warped_norm = warp_with_flow(ramp, zero_flow, base_grid=grid)
    assert warped_px.dtype == torch.float16 and warped_norm.dtype == torch.float16
    assert torch.allclose(warped_px, ramp, atol=1e-3)
    assert torch.allclose(warped_norm, ramp, atol=1e-3)


def test_offset_align_is_resolution_invariant_and_fp16_safe():
    align = OffsetAlign(n_feats=4, lr_train_crop=16).eval()
    # Force constant +2.0 pixel horizontal flow independent of input.
    with torch.no_grad():
        for m in align.net:
            if isinstance(m, torch.nn.Conv2d):
                m.weight.zero_()
                m.bias.zero_()
        align.net[-1].bias[0] = 2.0

    for w in (16, 64, 128):
        x_coords = torch.arange(w, dtype=torch.float32).view(1, 1, 1, w).expand(1, 4, 8, w).contiguous()
        warped, flow = align(x_coords, x_coords)
        assert torch.allclose(flow[:, 0], torch.full_like(flow[:, 0], 2.0))
        # Interior pixels should shift by exactly +2.0 pixels at EVERY width.
        interior = warped[:, 0, 2:-2, 4:-4] - x_coords[:, 0, 2:-2, 4:-4]
        assert torch.allclose(interior, torch.full_like(interior, 2.0), atol=1e-4)

    # Also verify fp16 inputs do not hit grid_sample dtype mismatch.
    x_half = torch.rand(1, 4, 16, 32, dtype=torch.float16)
    align_half = align.half()
    with torch.no_grad():
        w_half, f_half = align_half(x_half, x_half)
    assert w_half.dtype == torch.float16 and f_half.dtype == torch.float16


def test_propvsr_pixel_flow_is_resolution_invariant_and_scales_causal_post():
    model = PropVSRNet(scale=2, n_feats=4, n_resblocks=1, T=3, prop_blocks=1,
                       causal_post=True, causal_post_blocks=1, flow_units="pixels").eval()

    # Exact pixel warp of a coordinate ramp by +2px at two different resolutions.
    for h, w in ((32, 32), (48, 96)):
        ramp = torch.arange(w, dtype=torch.float32).view(1, 1, 1, w).expand(1, 4, h, w).contiguous()
        flow_lr = torch.zeros(1, 2, h, w)
        flow_lr[:, 0] = 2.0
        warped = model._warp_feat(ramp, flow_lr)
        shift = warped[:, 0, 2:-2, 4:-4] - ramp[:, 0, 2:-2, 4:-4]
        assert torch.allclose(shift, torch.full_like(shift, 2.0), atol=1e-4)

    # Causal post-trunk feature is at HR (2x); a 2px LR flow must become 4px at HR.
    hr_feat = torch.zeros(1, 4, 64, 64)
    flow_lr = torch.zeros(1, 2, 32, 32)
    flow_lr[:, 0] = 2.0
    flow_lr[:, 1] = -1.5
    flow_hr = model._flow_to_feature_size(flow_lr, hr_feat)
    assert flow_hr.shape == (1, 2, 64, 64)
    assert torch.allclose(flow_hr[:, 0], torch.full_like(flow_hr[:, 0], 4.0), atol=1e-4)
    assert torch.allclose(flow_hr[:, 1], torch.full_like(flow_hr[:, 1], -3.0), atol=1e-4)


@pytest.mark.parametrize("variant", ["spectrum", "highpass"])
@pytest.mark.parametrize("mode", ["l1", "l2"])
def test_frequency_loss_ignores_dc_and_penalizes_nyquist(variant, mode):
    loss_fn = FrequencyLoss(cutoff=0.25, mode=mode, variant=variant)
    # Pure DC shift (constant images): high-pass loss must be zero.
    c1 = torch.full((2, 3, 32, 32), 0.2)
    c2 = torch.full((2, 3, 32, 32), 0.8)
    dc_loss = float(loss_fn(c1, c2))
    assert dc_loss < 1e-6, f"{variant}/{mode} penalized pure DC: {dc_loss}"

    # Pure Nyquist checkerboard vs flat mean: high-pass loss must be substantial.
    yy, xx = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
    checker = (((yy + xx) % 2).float() * 0.5 + 0.25).view(1, 1, 32, 32).expand(2, 3, 32, 32)
    flat = torch.full_like(checker, 0.5)
    hf_loss = float(loss_fn(checker, flat))
    assert hf_loss > 0.01, f"{variant}/{mode} missed Nyquist energy: {hf_loss}"


def test_sisr_gan_step_preserves_out_of_range_gradients_and_unscales():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    G = EDSRLite(scale=2, n_feats=8, n_resblocks=1).to(device)
    D = PatchDiscriminator(in_ch=3, base=8, n_layers=2, spectral=True).to(device)
    args = types.SimpleNamespace(lr_G=1e-3, lr_D=1e-3, wd=0.0, steps=100)
    o = make_gan_optim(G, D, args)

    # Track unscale_ calls on both scalers.
    unscaled = {"D": 0, "G": 0}
    orig_unscale_d = o.scaler_D.unscale_
    orig_unscale_g = o.scaler_G.unscale_

    def wrap_d(opt):
        unscaled["D"] += 1
        return orig_unscale_d(opt)

    def wrap_g(opt):
        unscaled["G"] += 1
        return orig_unscale_g(opt)

    o.scaler_D.unscale_ = wrap_d
    o.scaler_G.unscale_ = wrap_g

    # Push G output above 1.0; without clamping, rec_loss still produces non-zero grads.
    with torch.no_grad():
        G.tail[1].bias.fill_(1.5)

    rec_loss = CompositeLoss(l_pix=1.0, l_grad=0.0, l_freq=0.0, l_perc=0.0, variant="sisr").to(device)
    lr_img = torch.rand(2, 3, 16, 16, device=device)
    hr_img = torch.rand(2, 3, 32, 32, device=device)
    before_bias = G.tail[1].bias.detach().clone()
    # Run 3 steps so GradScaler can back off from init_scale=65536 if step 1 overflows fp16.
    for step in range(1, 4):
        gan_step(G, D, lr_img, hr_img, rec_loss, o, step=step, adv_weight=0.0, adv_warmup=10, fm_weight=0.0)
    assert unscaled["D"] == 3 and unscaled["G"] == 3
    assert G.tail[1].bias.grad is not None and torch.isfinite(G.tail[1].bias.grad).all()
    assert float(G.tail[1].bias.grad.abs().sum()) > 0.0
    assert (G.tail[1].bias < before_bias).all(), "Out-of-range prediction was not pulled back toward [0, 1]"


def test_patch_hinge_operates_per_patch():
    # Half patches easy (+10), half failing (-5): mean is +2.5 (>1),
    # so premature spatial averaging would falsely produce 0 hinge loss.
    real_logits = torch.tensor([[[[10.0, 10.0], [-5.0, -5.0]]]])
    fake_logits = torch.tensor([[[[-10.0, -10.0], [5.0, 5.0]]]])
    assert float(d_hinge(real_logits.mean(dim=(2, 3)), fake_logits.mean(dim=(2, 3)))) == 0.0
    assert float(d_hinge(real_logits, fake_logits)) > 5.0


def test_vsr_resume_compat_helpers():
    G = VSRNet(scale=2, n_feats=8, n_resblocks=1, T=3)
    tl_params = [torch.nn.Parameter(torch.zeros(4)) for _ in range(2)]
    old_opt = torch.optim.AdamW(G.parameters(), lr=1e-4)
    # Run one dummy step so state dict has entries.
    G([torch.rand(1, 3, 16, 16) for _ in range(3)]).sum().backward()
    old_opt.step()
    old_sd = old_opt.state_dict()

    new_opt = torch.optim.AdamW(list(G.parameters()) + tl_params, lr=1e-4)
    _load_opt_G_compat(new_opt, old_sd, len(list(G.parameters())), len(tl_params))
    assert len(new_opt.param_groups[0]["params"]) == len(list(G.parameters())) + len(tl_params)

    # Legacy 9-ch 'D' maps cleanly to Dt on resume.
    D = PatchDiscriminator(in_ch=3, base=8, n_layers=2, spectral=True)
    Dt = PatchDiscriminator(in_ch=9, base=8, n_layers=2, spectral=True)
    legacy_dt = PatchDiscriminator(in_ch=9, base=8, n_layers=2, spectral=True)
    opt_D = torch.optim.AdamW(D.parameters(), lr=1e-4)
    opt_Dt = torch.optim.AdamW(Dt.parameters(), lr=1e-4)
    sched_D = torch.optim.lr_scheduler.CosineAnnealingLR(opt_D, T_max=10)
    sched_Dt = torch.optim.lr_scheduler.CosineAnnealingLR(opt_Dt, T_max=10)
    _load_discriminators_resume({"D": legacy_dt.state_dict()}, D, Dt, opt_D, opt_Dt, sched_D, sched_Dt)
    assert torch.equal(Dt.blocks[0][0].weight_orig, legacy_dt.blocks[0][0].weight_orig)
