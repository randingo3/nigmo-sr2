"""Every shipped YAML config must parse against its trainer (unknown keys are errors)."""
import importlib
from pathlib import Path

import pytest

from nigmo_sr.common.config import parse_with_config

ROOT = Path(__file__).resolve().parents[1]
TRAINERS = {
    "sisr/edsr_paired.yaml": "nigmo_sr.sisr.train.supervised",
    "sisr/edsr_gan_paired.yaml": "nigmo_sr.sisr.train.gan_paired",
    "sisr/blindsr_unet_hronly.yaml": "nigmo_sr.sisr.train.gan_hronly",
    "sisr/blindsr_unet_v2_large_augtest4.yaml": "nigmo_sr.sisr.train.gan_hronly",
    "sisr/plksr_xl_augtest4.yaml": "nigmo_sr.sisr.train.gan_hronly",
    "sisr/hat_large_augtest4.yaml": "nigmo_sr.sisr.train.gan_hronly",
    "sisr/dat_large_augtest4.yaml": "nigmo_sr.sisr.train.gan_hronly",
    "vsr/vsrnet_offset_attn_gan.yaml": "nigmo_sr.vsr.train.gan",
    "vsr/propvsr_causal_gan.yaml": "nigmo_sr.vsr.train.gan",
    "vsr/basicvsrpp_x2.yaml": "nigmo_sr.vsr.train.basicvsrpp",
    "vsr/propvsr_hronly_gan.yaml": "nigmo_sr.vsr.train.gan",
}


def _parser(mod):
    m = importlib.import_module(mod)
    if hasattr(m, "build_parser"):
        return m.build_parser()
    from nigmo_sr.vsr.train.args import build_gan_parser
    return build_gan_parser()


def test_every_config_is_covered():
    shipped = {str(p.relative_to(ROOT / "configs")).replace("\\", "/") for p in (ROOT / "configs").rglob("*.yaml")}
    assert shipped == set(TRAINERS)


@pytest.mark.parametrize("cfg", sorted(TRAINERS))
def test_config_parses(cfg):
    args = parse_with_config(_parser(TRAINERS[cfg]),
                             ["--config", str(ROOT / "configs" / cfg), "--exp_name", "x", "--dataset", "d"])
    assert args.exp_name == "x"


def test_cli_overrides_config(tmp_path):
    cfg = ROOT / "configs" / "sisr" / "blindsr_unet_hronly.yaml"
    args = parse_with_config(_parser(TRAINERS["sisr/blindsr_unet_hronly.yaml"]),
                             ["--config", str(cfg), "--exp_name", "x", "--dataset", "d", "--batch_size", "3"])
    assert args.batch_size == 3 and args.model_preset == "small"


def test_unknown_config_key_is_an_error(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("adv_wamup: 10\n")
    with pytest.raises(SystemExit):
        parse_with_config(_parser("nigmo_sr.sisr.train.gan_hronly"), ["--config", str(bad), "--exp_name", "x", "--dataset", "d"])
