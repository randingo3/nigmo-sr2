"""Behaviour of the unified checkpoint loading (new code; no legacy fixtures)."""
import os

import pytest
import torch

import impl
from helpers import seed_all, seeded_fill
from test_archs import build


def _formats(model):
    sd = model.state_dict()
    return {
        "G": {"G": sd, "D": {}, "step": 3},
        "model": {"model": sd},
        "raw": sd,
        "module_prefix": {"G": {"module." + k: v for k, v in sd.items()}},
    }


@pytest.mark.parametrize("name", ["sisr_edsr_x1", "sisr_edsr_x2", "sisr_edsr_x4", "sisr_edsr_x2_k5",
                                  "sisr_unet_tiny_x1", "sisr_unet_tiny_x2", "sisr_unet_tiny_x4"])
def test_sisr_rebuild_from_any_format(name):
    src = seeded_fill(build(name)).eval()
    x = torch.rand(1, 3, 32, 32, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        ref = src(x)
    for fmt, obj in _formats(src).items():
        model, cfg = impl.sisr_build_from_checkpoint(obj)
        with torch.no_grad():
            assert torch.allclose(model.eval()(x), ref, atol=1e-6), (name, fmt, cfg)


def test_sisr_arch_metadata_wins(tmp_path):
    from nigmo_sr.common.checkpoint import save_generator
    src = seeded_fill(build("sisr_unet_tiny_x2"))
    path = str(tmp_path / "g.pt")
    save_generator(src, path)
    obj = torch.load(path)
    assert obj["arch"]["name"] == "blindsr_unet" and obj["format"] == 2
    model, cfg = impl.sisr_build_from_checkpoint(obj)
    assert cfg["base_ch"] == 64 and not os.path.exists(path + ".tmp")


def test_sisr_force_arch_mismatch():
    with pytest.raises(ValueError):
        impl.sisr_build_from_checkpoint(build("sisr_edsr_x2").state_dict(), force_arch="blindsr_unet")


@pytest.mark.parametrize("name", ["vsr_vsrnet_x2", "vsr_vsrnet_x4", "vsr_propvsr_x2", "vsr_propvsr_x4",
                                  "vsr_propvsr_causal_x2"])
def test_vsr_rebuild_from_state_dict(name):
    src = seeded_fill(build(name)).eval()
    frames = [torch.rand(1, 3, 24, 24, generator=torch.Generator().manual_seed(i)) for i in range(src.T)]
    with torch.no_grad():
        ref = src(frames)
    overrides = {"T": src.T}
    if getattr(src, "align", None) is not None:  # VSRNet: runtime config not stored in weights
        overrides["lr_train_crop"] = src.align.lr_train_crop
    if hasattr(src, "flow_units"):  # PropVSR: flow_units lives in arch metadata, not weights
        overrides["flow_units"] = src.flow_units
    for fmt, obj in _formats(src).items():
        model, cfg = impl.vsr_build_from_checkpoint(obj, overrides)
        with torch.no_grad():
            assert torch.allclose(model.eval()(frames), ref, atol=1e-6), (name, fmt, cfg)


def test_vsrnet_lr_train_crop_from_train_config():
    src = build("vsr_vsrnet_x2")
    obj = {"G": src.state_dict(), "train_config": {"T": 3, "hr_crop": 96, "scale": 2}}
    model, cfg = impl.vsr_build_from_checkpoint(obj)
    assert cfg["lr_train_crop"] == 48 and model.align.lr_train_crop == 48 and cfg["T"] == 3


def test_vsr_metadata_and_bvsrpp():
    from nigmo_sr.common.checkpoint import generator_payload
    for name in ("vsr_propvsr_causal_x2", "vsr_bvsrpp_oq_x2"):
        src = build(name)
        model, cfg = impl.vsr_build_from_checkpoint(generator_payload(src))
        assert type(model) is type(src)
        assert model.state_dict().keys() == src.state_dict().keys()
    # pre-"name" BasicVSR++ checkpoints (model + arch without name)
    src = build("vsr_bvsrpp_native_x1")
    arch = src.arch_config(); arch.pop("name")
    model, cfg = impl.vsr_build_from_checkpoint({"model": src.state_dict(), "arch": arch})
    assert cfg["scale"] == 1


def test_vsr_enable_causal_post_on_old_checkpoint():
    src = build("vsr_propvsr_x2")
    model, cfg = impl.vsr_build_from_checkpoint({"G": src.state_dict()}, {"causal_post": True, "T": 3})
    assert model.post_refine is not None  # zero-init identity refiner
    assert cfg["flow_units"] == "normalized"  # legacy checkpoint without arch metadata


def test_propvsr_flow_units_metadata_and_legacy_fallback():
    from nigmo_sr.common.checkpoint import generator_payload
    src = build("vsr_propvsr_x2")
    assert src.flow_units == "pixels"
    # New checkpoints carry flow_units="pixels" in arch metadata.
    model_new, cfg_new = impl.vsr_build_from_checkpoint(generator_payload(src))
    assert cfg_new["flow_units"] == "pixels" and model_new.flow_units == "pixels"
    # Pre-fix checkpoints with arch metadata lacking flow_units fall back to "normalized".
    legacy_payload = generator_payload(src)
    legacy_payload["arch"].pop("flow_units")
    model_old, cfg_old = impl.vsr_build_from_checkpoint(legacy_payload)
    assert cfg_old["flow_units"] == "normalized" and model_old.flow_units == "normalized"


def test_vsr_mismatch_raises():
    sd = build("vsr_propvsr_x2").state_dict()
    sd.pop("tail.weight")
    with pytest.raises(RuntimeError):
        impl.vsr_build_from_checkpoint({"G": sd}, {"T": 3})


def test_stack_only_is_deterministic_and_trainable():
    seed_all(0)
    m = impl.vsr_vsrnet(scale=2, n_feats=16, n_resblocks=2, T=3, temporal_mode="stack_only").eval()
    assert "reduce.weight" in m.state_dict()
    frames = [torch.rand(1, 3, 16, 16) for _ in range(3)]
    with torch.no_grad():
        assert torch.equal(m(frames), m(frames))
        assert torch.allclose(m.forward_from_feats([m.feat(f) for f in frames]), m(frames), atol=1e-6)
