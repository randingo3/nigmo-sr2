"""Tests for Block 2 architecture-specific fixes and optimizations (B2-1 .. B2-10)."""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from nigmo_sr.common.checkpoint import generator_payload
from nigmo_sr.sisr.archs import BlindSRUNet, EDSRLite, build_from_checkpoint as sisr_build
from nigmo_sr.sisr.archs.blindsr_unet.layers import LayerNorm2d
from nigmo_sr.sisr.inference.tiling import forward_tiled_batched, forward_whole
from nigmo_sr.vsr.archs import BasicVSRPP, PropVSRNet, VSRNet
from nigmo_sr.vsr.archs.basicvsrpp.alignment import SecondOrderDeformableAlignment
from nigmo_sr.vsr.data import HROnlyBasicVSRPPClipDataset, HROnlyBasicVSRPPValDataset
from nigmo_sr.vsr.train.args import build_basicvsrpp_parser


def test_blindsr_unet_bottleneck_respects_dw_kernel_size():
    m = BlindSRUNet(
        scale=2, base_ch=16, ch_mults=(1, 2, 4), enc_depths=(1, 1, 1),
        bottleneck_depth=2, dec_depths=(1, 1), cond_dim=32,
        dw_kernel_size=7, attn_heads=4, attn_window=4, attn_every=2,
    )
    # Block 0 is BottleneckAttentionBlock (ffn.dw), Block 1 is CondGatedDWBlock (dw).
    assert tuple(m.bottleneck.blocks[0].ffn.dw.weight.shape[-2:]) == (7, 7)
    assert tuple(m.bottleneck.blocks[1].dw.weight.shape[-2:]) == (7, 7)


def test_blindsr_unet_small_input_no_reflect_pad_crash():
    m = BlindSRUNet(
        scale=2, base_ch=16, ch_mults=(1, 2, 4), enc_depths=(1, 1, 1),
        bottleneck_depth=2, dec_depths=(1, 1), cond_dim=32,
        attn_heads=4, attn_window=8, attn_every=1,
    ).eval()
    # 16x16 LR -> 4x4 bottleneck (< window_size=8), which previously crashed reflect padding.
    for size in (12, 16, 20):
        x = torch.rand(1, 3, size, size)
        with torch.no_grad():
            y = m(x)
        assert y.shape == (1, 3, size * 2, size * 2) and torch.isfinite(y).all()


def test_blindsr_unet_fused_layernorm2d_matches_naive():
    torch.manual_seed(0)
    ln = LayerNorm2d(16)
    with torch.no_grad():
        ln.weight.uniform_(0.5, 1.5)
        ln.bias.uniform_(-0.2, 0.2)
    x = torch.randn(2, 16, 12, 14)
    mean = x.mean(dim=1, keepdim=True)
    var = (x - mean).pow(2).mean(dim=1, keepdim=True)
    ref = ((x - mean) / torch.sqrt(var + ln.eps)) * ln.weight + ln.bias
    assert torch.allclose(ln(x), ref, atol=1e-5)


def test_blindsr_unet_global_cond_and_feathered_tiling():
    torch.manual_seed(0)
    m = BlindSRUNet(
        scale=2, base_ch=16, ch_mults=(1, 2, 4), enc_depths=(1, 1, 1),
        bottleneck_depth=2, dec_depths=(1, 1), cond_dim=32,
        attn_heads=4, attn_window=4, attn_every=2,
    ).eval()

    # Track deg_encoder calls during tiled inference: must be called ONCE for the whole image.
    calls = {"n": 0}
    orig_enc = m.deg_encoder.forward

    def counted_enc(x):
        calls["n"] += 1
        return orig_enc(x)

    m.deg_encoder.forward = counted_enc
    img = torch.rand(3, 40, 40)
    out = forward_tiled_batched(m, img, device="cpu", scale=2, tile=16, pad=6, tile_batch=2,
                                use_amp=False, channels_last=False)
    assert calls["n"] == 1
    assert out.shape == (3, 80, 80) and torch.isfinite(out).all()

    # Edge case: pad >= image size should fall back to replicate padding without crashing.
    small = torch.rand(3, 12, 12)
    out_small = forward_tiled_batched(m, small, device="cpu", scale=2, tile=12, pad=16, tile_batch=2,
                                      use_amp=False, channels_last=False)
    assert out_small.shape == (3, 24, 24) and torch.isfinite(out_small).all()


def test_basicvsrpp_chunked_flow_and_batched_reconstruct_exact():
    torch.manual_seed(0)
    m = BasicVSRPP(scale=2, mid_channels=16, num_blocks=1, feat_blocks=1,
                   reconstruction_blocks=1, deform_groups=4).eval()
    lqs = torch.rand(1, 5, 3, 64, 64)
    with torch.no_grad():
        f_full, b_full = m.compute_flow(lqs, flow_chunk=0)
        f_chk, b_chk = m.compute_flow(lqs, flow_chunk=2)
        assert torch.allclose(f_full, f_chk, atol=1e-5)
        assert torch.allclose(b_full, b_chk, atol=1e-5)

        out_eval = m(lqs)
        m.train()
        out_train = m(lqs)
        assert torch.allclose(out_eval, out_train, atol=1e-5)


def test_basicvsrpp_rejects_odd_deform_groups():
    with pytest.raises(ValueError, match="even integer"):
        SecondOrderDeformableAlignment(channels=16, deform_groups=1)
    with pytest.raises(ValueError, match="even integer"):
        SecondOrderDeformableAlignment(channels=15, deform_groups=3)


def test_basicvsrpp_hr_only_datasets_and_parser(data_root):
    # data_root has vHR/seq0..seq1 with 6 frames of 64x64.
    hr_root = str(data_root / "vHR")
    ds = HROnlyBasicVSRPPClipDataset(
        hr_root, scale=2, hr_crop=32, num_frames=4, lr_degrade_prob=0.0, deterministic_seed=7
    )
    lr, hr, name, start = ds[0]
    assert lr.shape == (4, 3, 16, 16) and hr.shape == (4, 3, 32, 32)
    assert isinstance(name, str) and isinstance(start, int)

    val_ds = HROnlyBasicVSRPPValDataset(hr_root, scale=2, seq_len=4, val_crop=32, degrade=False)
    vlr, vhr, vname = val_ds[0]
    assert vlr.shape == (4, 3, 16, 16) and vhr.shape == (4, 3, 32, 32)

    ap = build_basicvsrpp_parser()
    args = ap.parse_args(["--dataset", "dummy", "--hr_only", "--l_perc", "0.1", "--adv_weight", "1e-3"])
    assert args.hr_only is True and args.l_perc == pytest.approx(0.1) and args.adv_weight == pytest.approx(1e-3)


def test_propvsr_center_only_propagation_and_short_clip_mirror():
    torch.manual_seed(0)
    m = PropVSRNet(scale=2, n_feats=8, n_resblocks=1, T=5, prop_blocks=1).eval()
    frames = [torch.rand(1, 3, 16, 16) for _ in range(5)]
    with torch.no_grad():
        out, aux = m(frames, return_aux=True)
        # Forward stops at center=2 -> indices 3, 4 are None; backward stops at center=2 -> indices 0, 1 are None.
        assert aux["fwd_flows"][1] is not None and aux["fwd_flows"][2] is not None
        assert aux["fwd_flows"][3] is None and aux["fwd_flows"][4] is None
        assert aux["bwd_flows"][3] is not None and aux["bwd_flows"][2] is not None
        assert aux["bwd_flows"][0] is None and aux["bwd_flows"][1] is None

        # Short clips (< T//2 + 1) must not raise IndexError in infer_sequence.
        for n_frames in (1, 2):
            short = [torch.rand(1, 3, 16, 16) for _ in range(n_frames)]
            outs = m.infer_sequence(short, T=5)
            assert len(outs) == n_frames and outs[0].shape == (1, 3, 32, 32)


def test_vsrnet_short_clip_mirror():
    torch.manual_seed(0)
    m = VSRNet(scale=2, n_feats=8, n_resblocks=1, T=5).eval()
    with torch.no_grad():
        for n_frames in (1, 2):
            short = [torch.rand(1, 3, 16, 16) for _ in range(n_frames)]
            outs = m.infer_sequence(short, T=5)
            assert len(outs) == n_frames and outs[0].shape == (1, 3, 32, 32)


def test_edsr_opt_in_global_residual_and_upsample_act():
    m = EDSRLite(scale=4, n_feats=8, n_resblocks=2, global_residual=True, upsample_act=True).eval()
    # Verify ReLU exists inside x4 Upsampler.
    assert any(isinstance(sub, nn.ReLU) for sub in m.tail[0])

    # Zeroing final conv yields exact bicubic upsample when global_residual=True.
    with torch.no_grad():
        m.tail[1].weight.zero_()
        m.tail[1].bias.zero_()
    x = torch.rand(1, 3, 16, 16)
    with torch.no_grad():
        y = m(x)
        bic = F.interpolate(x, scale_factor=4, mode="bicubic", align_corners=False)
    assert torch.allclose(y, bic, atol=1e-6)

    # Round-trip via metadata payload preserves both flags.
    rebuilt, cfg = sisr_build(generator_payload(m))
    assert cfg["global_residual"] is True and cfg["upsample_act"] is True
    with torch.no_grad():
        assert torch.allclose(rebuilt.eval()(x), y, atol=1e-6)

    # Raw x4 state dict without metadata still auto-detects upsample_act=True.
    rebuilt_raw, cfg_raw = sisr_build(m.state_dict())
    assert cfg_raw.get("upsample_act") is True and rebuilt_raw.upsample_act is True
