"""Unit tests for HAT (CVPR 2023) and DAT (ICCV 2023) SISR architectures."""
import pytest
import torch

from nigmo_sr.common.checkpoint import save_generator
from nigmo_sr.sisr.archs import (
    ARCHS,
    DAT,
    DAT_PRESETS,
    HAT,
    HAT_PRESETS,
    build_from_checkpoint,
    infer_arch_and_config,
    make_generator,
)
from nigmo_sr.sisr.inference.tiling import forward_tiled_batched
from nigmo_sr.sisr.train.parsers import build_gan_hronly_parser


@pytest.mark.parametrize("scale", [1, 2, 4])
def test_hat_forward_arbitrary_shapes_and_scales(scale):
    m = HAT(scale=scale, embed_dim=24, depths=(2, 2), num_heads=(4, 4), window_size=4,
            overlap_ratio=0.5, icnr_init=True)
    # Odd/non-multiple of window_size
    x = torch.rand(2, 3, 13, 15)
    y = m(x)
    assert y.shape == (2, 3, 13 * scale, 15 * scale)
    assert torch.isfinite(y).all()


@pytest.mark.parametrize("scale", [1, 2, 4])
def test_dat_forward_arbitrary_shapes_and_scales(scale):
    m = DAT(scale=scale, embed_dim=24, depths=(2, 2), num_heads=(4, 4), split_size=(4, 8),
            icnr_init=True)
    # Non-multiple of split_size
    x = torch.rand(2, 3, 13, 17)
    y = m(x)
    assert y.shape == (2, 3, 13 * scale, 17 * scale)
    assert torch.isfinite(y).all()


@pytest.mark.parametrize("use_ckpt", [False, True])
def test_hat_and_dat_backward_and_checkpointing(use_ckpt):
    h = HAT(scale=2, embed_dim=24, depths=(2, 2), num_heads=(4, 4), window_size=4, use_checkpoint=use_ckpt)
    d = DAT(scale=2, embed_dim=24, depths=(2, 2), num_heads=(4, 4), split_size=(4, 8), use_checkpoint=use_ckpt)
    for model in (h, d):
        x = torch.rand(1, 3, 16, 16, requires_grad=True)
        y = model(x)
        y.mean().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_hat_checkpoint_roundtrip_and_state_inference(tmp_path):
    assert "hat" in ARCHS and set(HAT_PRESETS) >= {"tiny", "small", "large", "xl"}
    m = HAT(scale=2, embed_dim=24, depths=(2, 2), num_heads=(4, 4), window_size=4, overlap_ratio=0.5).eval()
    ckpt = tmp_path / "hat.pt"
    save_generator(m, str(ckpt))

    loaded, cfg = build_from_checkpoint(torch.load(ckpt, map_location="cpu"), force_arch="hat")
    assert cfg["name"] == "hat" and cfg["embed_dim"] == 24 and cfg["window_size"] == 4
    x = torch.rand(1, 3, 15, 19)
    with torch.no_grad():
        assert torch.allclose(m(x), loaded.eval()(x), atol=1e-6)

    raw_sd = m.state_dict()
    inferred = infer_arch_and_config(raw_sd)
    assert inferred["arch"] == "hat" and inferred["scale"] == 2 and inferred["window_size"] == 4
    loaded2, _ = build_from_checkpoint(raw_sd, force_arch="auto")
    with torch.no_grad():
        assert torch.allclose(m(x), loaded2.eval()(x), atol=1e-6)


def test_dat_checkpoint_roundtrip_and_state_inference(tmp_path):
    assert "dat" in ARCHS and set(DAT_PRESETS) >= {"tiny", "small", "large", "xl"}
    m = DAT(scale=2, embed_dim=24, depths=(2, 2), num_heads=(4, 4), split_size=(8, 16)).eval()
    ckpt = tmp_path / "dat.pt"
    save_generator(m, str(ckpt))

    loaded, cfg = build_from_checkpoint(torch.load(ckpt, map_location="cpu"), force_arch="dat")
    assert cfg["name"] == "dat" and cfg["embed_dim"] == 24 and list(cfg["split_size"]) == [8, 16]
    x = torch.rand(1, 3, 17, 19)
    with torch.no_grad():
        assert torch.allclose(m(x), loaded.eval()(x), atol=1e-6)

    raw_sd = m.state_dict()
    inferred = infer_arch_and_config(raw_sd)
    assert inferred["arch"] == "dat" and inferred["scale"] == 2 and inferred["embed_dim"] == 24
    loaded2, _ = build_from_checkpoint(raw_sd, force_arch="auto")
    with torch.no_grad():
        assert torch.allclose(m(x), loaded2.eval()(x), atol=1e-6)


def test_hat_and_dat_cli_overrides_and_tiling():
    ap = build_gan_hronly_parser()
    a_hat = ap.parse_args([
        "--dataset", "d", "--exp_name", "e", "--arch", "hat", "--model_preset", "tiny",
        "--embed_dim", "32", "--window_size", "4", "--overlap_ratio", "0.5", "--use_checkpoint",
    ])
    g_hat = make_generator(a_hat).eval()
    assert g_hat.arch_config()["embed_dim"] == 32 and g_hat.use_checkpoint is True

    a_dat = ap.parse_args([
        "--dataset", "d", "--exp_name", "e", "--arch", "dat", "--model_preset", "tiny",
        "--embed_dim", "32", "--split_h", "4", "--split_w", "8", "--use_checkpoint",
    ])
    g_dat = make_generator(a_dat).eval()
    assert g_dat.arch_config()["embed_dim"] == 32 and g_dat.split_size == (4, 8) and g_dat.use_checkpoint is True

    a_dat_no_ckpt = ap.parse_args([
        "--dataset", "d", "--exp_name", "e", "--arch", "dat", "--model_preset", "tiny",
        "--use_checkpoint", "--no_checkpoint",
    ])
    assert make_generator(a_dat_no_ckpt).use_checkpoint is False

    img = torch.rand(3, 30, 34)
    for g in (g_hat, g_dat):
        out = forward_tiled_batched(g, img, device="cpu", scale=2, tile=20, pad=8, tile_batch=2,
                                    use_amp=False, channels_last=False)
        assert out.shape == (3, 60, 68) and torch.isfinite(out).all()
