"""Unit tests for PLKSR (Partial Large Kernel Super-Resolution)."""
import argparse

import pytest
import torch

from nigmo_sr.common.checkpoint import save_generator
from nigmo_sr.sisr.archs import (
    ARCHS,
    PLKSR,
    PLKSR_PRESETS,
    build_from_checkpoint,
    build_generator,
    infer_arch_and_config,
    make_generator,
)
from nigmo_sr.sisr.inference.tiling import forward_tiled_batched
from nigmo_sr.sisr.train.parsers import build_gan_hronly_parser


@pytest.mark.parametrize("scale", [1, 2, 4])
def test_plksr_forward_shapes_and_scales(scale):
    m = PLKSR(scale=scale, dim=16, n_blocks=2, kernel_size=7, split_ratio=0.25, icnr_init=True)
    x = torch.rand(2, 3, 17, 19)
    y = m(x)
    assert y.shape == (2, 3, 17 * scale, 19 * scale)
    assert torch.isfinite(y).all()


def test_plksr_presets_and_variants():
    assert "plksr" in ARCHS
    for name in ("tiny", "small", "large", "xl"):
        assert name in PLKSR_PRESETS
    m_no_ea = PLKSR(scale=2, dim=16, n_blocks=2, kernel_size=5, use_ea=False, global_residual=False)
    x = torch.rand(1, 3, 16, 16, requires_grad=True)
    y = m_no_ea(x)
    y.mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m_no_ea.parameters())


def test_plksr_checkpoint_roundtrip_and_state_inference(tmp_path):
    m = PLKSR(scale=2, dim=24, n_blocks=3, kernel_size=13, split_ratio=0.25, ccm_ratio=2.0, use_ea=True)
    m.eval()
    ckpt_path = tmp_path / "plksr_test.pt"
    save_generator(m, str(ckpt_path))

    # 1) Full checkpoint with arch metadata
    loaded, cfg = build_from_checkpoint(torch.load(ckpt_path, map_location="cpu"), force_arch="plksr")
    assert cfg["name"] == "plksr"
    assert cfg["dim"] == 24 and cfg["n_blocks"] == 3 and cfg["kernel_size"] == 13
    x = torch.rand(1, 3, 20, 20)
    with torch.no_grad():
        assert torch.allclose(m(x), loaded.eval()(x), atol=1e-6)

    # 2) Raw state_dict without arch metadata (auto-inferred)
    raw_sd = m.state_dict()
    inferred = infer_arch_and_config(raw_sd)
    assert inferred["arch"] == "plksr"
    assert inferred["scale"] == 2 and inferred["dim"] == 24 and inferred["n_blocks"] == 3
    assert inferred["kernel_size"] == 13 and inferred["use_ea"] is True
    loaded2, _ = build_from_checkpoint(raw_sd, force_arch="auto")
    with torch.no_grad():
        assert torch.allclose(m(x), loaded2.eval()(x), atol=1e-6)


def test_plksr_make_generator_cli_overrides():
    ap = build_gan_hronly_parser()
    args = ap.parse_args([
        "--dataset", "d", "--exp_name", "e",
        "--arch", "plksr", "--model_preset", "tiny",
        "--plk_dim", "32", "--plk_n_blocks", "4", "--plk_kernel_size", "11",
        "--plk_split_ratio", "0.5", "--plk_ccm_ratio", "1.5", "--plk_no_ea",
        "--icnr_init",
    ])
    g = make_generator(args)
    cfg = g.arch_config()
    assert cfg["name"] == "plksr"
    assert cfg["dim"] == 32 and cfg["n_blocks"] == 4 and cfg["kernel_size"] == 11
    assert cfg["split_ratio"] == 0.5 and cfg["ccm_ratio"] == 1.5 and cfg["use_ea"] is False


def test_plksr_tiled_inference():
    m = PLKSR(scale=2, dim=16, n_blocks=2, kernel_size=7).eval()
    img = torch.rand(3, 40, 44)
    out = forward_tiled_batched(m, img, device="cpu", scale=2, tile=24, pad=8, tile_batch=2,
                                use_amp=False, channels_last=False)
    assert out.shape == (3, 80, 88)
    assert torch.isfinite(out).all()
