"""Tests for Block 4 deeper architectural upgrades (B4-1 .. B4-4)."""
import types

import torch
import torch.nn.functional as F

from nigmo_sr.common.checkpoint import generator_payload
from nigmo_sr.discriminators import UNetDiscriminatorSN, build_discriminator
from nigmo_sr.losses import CompositeLoss, d_hinge, feature_matching, g_hinge
from nigmo_sr.sisr.archs import BlindSRUNet, EDSRLite, build_from_checkpoint as sisr_build
from nigmo_sr.sisr.train.gan_step import gan_step, make_gan_optim
from nigmo_sr.vsr.archs import PropVSRNet, VSRNet, build_from_checkpoint as vsr_build
from nigmo_sr.vsr.inference.sliding import stream_sequence_SR_fast


def test_blindsr_unet_v2_rpb_shifted_window_and_icnr():
    torch.manual_seed(0)
    m = BlindSRUNet(
        scale=2, base_ch=16, ch_mults=(1, 2, 4), enc_depths=(1, 1, 1),
        bottleneck_depth=4, dec_depths=(1, 1), cond_dim=32,
        attn_heads=4, attn_window=4, attn_every=2,
        use_rpb=True, use_shifted_window=True, icnr_init=True,
    )
    # Consecutive attention blocks (0 and 2) must alternate shift_size 0 and ws//2=2.
    assert m.bottleneck.blocks[0].attn.shift_size == 0
    assert m.bottleneck.blocks[2].attn.shift_size == 2
    assert hasattr(m.bottleneck.blocks[0].attn, "relative_position_bias_table")

    # ICNR check: every group of 4 output channels in up2.up[0] starts identical.
    w = m.up2.up[0].weight.detach()
    assert torch.allclose(w[0], w[1]) and torch.allclose(w[0], w[2]) and torch.allclose(w[0], w[3])

    # Forward + backward across regular, non-multiple, and tiny single-window sizes.
    for h, w_in in ((64, 64), (50, 46), (16, 16)):
        x = torch.rand(1, 3, h, w_in, requires_grad=True)
        y = m(x)
        assert y.shape == (1, 3, h * 2, w_in * 2) and torch.isfinite(y).all()
        y.mean().backward()
        assert m.bottleneck.blocks[0].attn.relative_position_bias_table.grad is not None

    # Metadata round-trip + raw state-dict auto-detection of use_rpb.
    m.eval()
    x_eval = torch.rand(1, 3, 32, 32)
    with torch.no_grad():
        ref = m(x_eval)
    rebuilt, cfg = sisr_build(generator_payload(m))
    assert cfg["use_rpb"] is True and cfg["use_shifted_window"] is True
    with torch.no_grad():
        assert torch.allclose(rebuilt.eval()(x_eval), ref, atol=1e-5)

    rebuilt_raw, cfg_raw = sisr_build(m.state_dict())
    assert cfg_raw.get("use_rpb") is True and rebuilt_raw.use_rpb is True


def test_propvsr_and_vsrnet_pyramid_flow_and_global_residual():
    torch.manual_seed(0)
    # PropVSR with 3-level pyramid flow + global bicubic residual.
    prop = PropVSRNet(
        scale=2, n_feats=8, n_resblocks=2, T=3, prop_blocks=1,
        flow_type="pyramid", global_residual=True,
    )
    frames_odd = [torch.rand(1, 3, 35, 41) for _ in range(3)]
    out = prop(frames_odd)
    assert out.shape == (1, 3, 70, 82) and torch.isfinite(out).all()
    out.mean().backward()

    # Zero tail -> exact bicubic upsample of center frame in both forward() and streaming inference!
    prop.eval()
    with torch.no_grad():
        prop.tail.weight.zero_()
        prop.tail.bias.zero_()
        frames = [torch.rand(1, 3, 24, 24) for _ in range(4)]
        y_fwd = prop(frames[:3])
        bic = F.interpolate(frames[1], scale_factor=2, mode="bicubic", align_corners=False)
        assert torch.allclose(y_fwd, bic, atol=1e-5)
        stream_out = stream_sequence_SR_fast(prop, frames, torch.device("cpu"), T=3, precision="fp32")
        assert torch.allclose(stream_out[1], bic, atol=1e-5)

    # Checkpoint round-trip + raw state-dict detection of flow_type='pyramid'.
    rebuilt_p, cfg_p = vsr_build(generator_payload(prop))
    assert cfg_p["flow_type"] == "pyramid" and cfg_p["global_residual"] is True
    _, cfg_p_raw = vsr_build(prop.state_dict(), overrides={"T": 3})
    assert cfg_p_raw["flow_type"] == "pyramid" and cfg_p_raw["flow_units"] == "pixels"

    # VSRNet with 3-level pyramid feature alignment + global bicubic residual.
    vnet = VSRNet(
        scale=2, n_feats=8, n_resblocks=2, T=3,
        temporal_mode="offset_attn", align_type="pyramid", global_residual=True,
    )
    out_v = vnet(frames_odd)
    assert out_v.shape == (1, 3, 70, 82) and torch.isfinite(out_v).all()
    out_v.mean().backward()
    rebuilt_v, cfg_v = vsr_build(generator_payload(vnet))
    assert cfg_v["align_type"] == "pyramid" and cfg_v["global_residual"] is True
    _, cfg_v_raw = vsr_build(vnet.state_dict(), overrides={"T": 3})
    assert cfg_v_raw["align_type"] == "pyramid"


def test_causal_post_occlusion_and_hard_scene_cut_reset():
    torch.manual_seed(0)
    m = PropVSRNet(
        scale=2, n_feats=8, n_resblocks=1, T=3, prop_blocks=1,
        causal_post=True, causal_post_blocks=1, causal_occlusion=True,
    ).eval()
    assert m.post_refine.in_conv.weight.shape[1] == 8 * 3 + 1

    # Give non-zero gate bias so gate would be > 0.5 without occlusion/scene-cut attenuation.
    with torch.no_grad():
        m.post_refine.gate.bias.fill_(2.0)

    black = torch.zeros(1, 3, 24, 24)
    white = torch.ones(1, 3, 24, 24)
    with torch.no_grad():
        _, st_black = m([black, black, black], return_state=True)
        # Same scene: gate stays active (> 0.5).
        _, aux_same = m([black, black, black], return_aux=True, prev_post_feat=st_black, prev_lr=black)
        assert float(aux_same["post_gate"].mean()) > 0.5
        # Hard scene cut (black -> white): gate must be zeroed out cleanly!
        _, aux_cut = m([black, white, white], return_aux=True, prev_post_feat=st_black, prev_lr=black)
        assert float(aux_cut["post_gate"].abs().max()) == 0.0

        # Streaming inference runs cleanly with causal_occlusion=True.
        outs = stream_sequence_SR_fast(m, [black, black, white, white], torch.device("cpu"), T=3, precision="fp32")
        assert len(outs) == 4 and all(torch.isfinite(o).all() for o in outs)

    # Raw state-dict detection of causal_occlusion=True.
    _, cfg_raw = vsr_build(m.state_dict(), overrides={"T": 3})
    assert cfg_raw["causal_post"] is True and cfg_raw.get("causal_occlusion") is True


def test_unet_discriminator_sn_spatial_temporal_and_gan_step():
    torch.manual_seed(0)
    for in_ch in (3, 9):
        D = build_discriminator("unet", in_ch=in_ch, base=16, spectral=True)
        assert isinstance(D, UNetDiscriminatorSN)
        # Odd spatial size tests skip-connection interpolation alignment.
        x = torch.rand(2, in_ch, 37, 51)
        logits, feats = D(x, return_feats=True)
        assert logits.shape == (2, 1, 37, 51) and len(feats) == 6
        assert torch.isfinite(logits).all()

    # Full SISR gan_step drop-in with UNetDiscriminatorSN.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    G = EDSRLite(scale=2, n_feats=8, n_resblocks=1).to(device)
    D_unet = build_discriminator("unet", in_ch=3, base=16, spectral=True).to(device)
    o = make_gan_optim(G, D_unet, types.SimpleNamespace(lr_G=1e-3, lr_D=1e-3, wd=0.0, steps=50))
    rec_loss = CompositeLoss(l_pix=1.0, variant="sisr").to(device)
    lr = torch.rand(2, 3, 16, 16, device=device)
    hr = torch.rand(2, 3, 32, 32, device=device)
    res = gan_step(G, D_unet, lr, hr, rec_loss, o, step=1, adv_weight=1e-3, adv_warmup=10, fm_weight=1.0)
    assert torch.isfinite(res["loss_G"]) and torch.isfinite(res["loss_D"])
