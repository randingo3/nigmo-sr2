"""Training Launcher: the command it builds is exactly what the trainers parse."""
import shlex
import subprocess
import sys

import pytest

from nigmo_sr.apps.train_launcher import model as M
from nigmo_sr.common.config import load_config, parse_with_config

TRAINER_IDS = [t.key for t in M.TRAINERS]


def _parse(trainer, argv):
    args = list(argv[1:])
    if "--config" in args:
        i = args.index("--config") + 1
        args[i] = str(M.REPO_ROOT / args[i])
    return parse_with_config(trainer.build_parser(), args)


@pytest.mark.parametrize("key", TRAINER_IDS)
def test_form_covers_every_visible_flag(key):
    t = M.TRAINERS_BY_KEY[key]
    fields = M.fields_for(t.build_parser())
    dests = [f.dest for f in fields]
    assert len(dests) == len(set(dests)) > 20
    assert "config" not in dests and "help" not in dests and "val_save_dir" not in dests   # suppressed / implicit
    assert all(f.flag.startswith("--") for f in fields)
    assert {"dataset", "host", "steps"} <= set(dests)


def test_shipped_configs_are_offered_to_their_trainer():
    expected = {   # same mapping as tests/test_configs.py
        "configs/sisr/edsr_paired.yaml": "sisr-supervised",
        "configs/sisr/edsr_gan_paired.yaml": "sisr-gan",
        "configs/sisr/blindsr_unet_hronly.yaml": "sisr-gan-hronly",
        "configs/sisr/blindsr_unet_v2_large_augtest4.yaml": "sisr-gan-hronly",
        "configs/sisr/plksr_xl_augtest4.yaml": "sisr-gan-hronly",
        "configs/sisr/hat_large_augtest4.yaml": "sisr-gan-hronly",
        "configs/sisr/dat_large_augtest4.yaml": "sisr-gan-hronly",
        "configs/vsr/vsrnet_offset_attn_gan.yaml": "vsr-gan",
        "configs/vsr/propvsr_causal_gan.yaml": "vsr-gan",
        "configs/vsr/propvsr_hronly_gan.yaml": "vsr-gan",
        "configs/vsr/basicvsrpp_x2.yaml": "vsr-basicvsrpp",
    }
    for cfg, key in expected.items():
        assert cfg in M.compatible_configs(M.TRAINERS_BY_KEY[key]), cfg
    assert "configs/vsr/basicvsrpp_x2.yaml" not in M.compatible_configs(M.TRAINERS_BY_KEY["vsr-gan"])


CHANGES = {
    "sisr-supervised": {"exp_name": "run a", "dataset": "faces", "steps": 1234, "lr": 3e-4, "lpips": True,
                        "arch": "blindsr_unet", "pretrained": "models/x y.pt"},
    "sisr-gan": {"exp_name": "g", "dataset": "d", "scale": 4, "adv_weight": 0.005, "crop_mode": "center"},
    "sisr-gan-hronly": {"exp_name": "h", "dataset": "d", "save_lr_augs": True, "lr_degrade_prob": 0.7},
    "vsr-gan": {"exp_name": "v", "dataset": "d", "amp": True, "hr_only": True, "degrade_preset": "ntsc_composite_tv",
                "T": 7, "temporal_mode": "propagation"},
    "vsr-basicvsrpp": {"exp_name": "b", "dataset": "d", "propagation_mode": "output_quarter", "no_vflip": True},
}


@pytest.mark.parametrize("key", TRAINER_IDS)
@pytest.mark.parametrize("target", ["local", "colab"])
def test_command_round_trips_through_the_trainer_parser(key, target):
    t = M.TRAINERS_BY_KEY[key]
    values = CHANGES[key]
    argv = M.build_argv(t, values, target=target)
    assert argv[0] == t.mode
    assert M.check(t, argv) is None
    ns = _parse(t, argv)
    for dest, value in values.items():
        assert getattr(ns, dest) == value, dest
    assert ns.host == target
    # unchanged flags are left out (only required ones, changed ones and --host on Colab)
    assert len([a for a in argv if a.startswith("--")]) == len(values) + (target == "colab")


@pytest.mark.parametrize("key", TRAINER_IDS)
def test_configs_and_their_overrides(key):
    t = M.TRAINERS_BY_KEY[key]
    for cfg in M.compatible_configs(t):
        values = {"dataset": "d", "exp_name": "e"}
        argv = M.build_argv(t, values, config=cfg)
        assert argv[1:3] == ["--config", cfg] and M.check(t, argv) is None
        ns = _parse(t, argv)
        for k, v in load_config(str(M.REPO_ROOT / cfg)).items():
            if k not in values:
                assert getattr(ns, k) == v, (cfg, k)
        # a value equal to the config's is not repeated on the command line
        some = next(iter(load_config(str(M.REPO_ROOT / cfg))))
        same = dict(values, **{some: load_config(str(M.REPO_ROOT / cfg))[some]})
        assert f"--{some}" not in M.build_argv(t, same, config=cfg)


def test_missing_required_and_invalid_combinations_are_reported():
    t = M.TRAINERS_BY_KEY["sisr-gan"]
    assert "required" in M.check(t, M.build_argv(t, {}))
    v = M.TRAINERS_BY_KEY["vsr-gan"]
    err = M.check(v, M.build_argv(v, {"dataset": "d", "causal_post": True}))
    assert "propagation" in err                                         # the trainer's own validation
    assert "degrade_preset" in M.check(v, M.build_argv(v, {"dataset": "d", "degrade_preset": "nope"}))


def test_flags_a_config_turns_on_are_reported():
    t = M.TRAINERS_BY_KEY["vsr-gan"]
    cfg = next(c for c in M.compatible_configs(t) if load_config(str(M.REPO_ROOT / c)).get("amp"))
    assert M.flags_stuck_on(t, {"amp": False}, cfg) == ["amp"]
    assert M.flags_stuck_on(t, {"amp": True}, cfg) == [] and M.flags_stuck_on(t, {"amp": False}, None) == []


def test_field_parsing():
    f = {x.dest: x for x in M.fields_for(M.TRAINERS_BY_KEY["vsr-gan"].build_parser())}
    assert f["steps"].parse(" 500 ") == 500 and f["lr_G"].parse("2e-4") == 2e-4
    assert f["temporal_mode"].parse("propagation") == "propagation"
    assert f["pretrained"].parse("") is None and f["pretrained"].browse == "file"
    for dest, text, message in (("steps", "1.5", "whole number"), ("lr_G", "fast", "number"),
                                ("temporal_mode", "nope", "one of")):
        with pytest.raises(ValueError, match=message):
            f[dest].parse(text)


def test_shell_formatting_and_quoting():
    t = M.TRAINERS_BY_KEY["sisr-supervised"]
    argv = M.build_argv(t, {"exp_name": "my run's", "dataset": "d", "pretrained": "C:/models/a b.pt"})
    ps = M.format_command(t, argv, shell="powershell", repo="S:/repo")
    assert ps.startswith("cd S:/repo\npython scripts\\train_sisr.py supervised `\n")
    assert "--exp_name 'my run''s'" in ps and "--pretrained 'C:/models/a b.pt'" in ps
    cmd = M.format_command(t, argv, shell="cmd", multiline=False, cd=False)
    assert cmd.strip().startswith("python scripts\\train_sisr.py supervised --")
    assert '"C:/models/a b.pt"' in cmd and " ^" not in cmd
    sh = M.format_command(t, argv, shell="bash", cd=False, python="/opt/py 3/bin/python")
    assert shlex.split(sh.replace("\\\n", " "))[:3] == ["/opt/py 3/bin/python", "scripts/train_sisr.py", "supervised"]
    assert shlex.split(sh.replace("\\\n", " "))[3:] == argv[1:]
    colab = M.format_command(t, M.build_argv(t, {"exp_name": "e", "dataset": "d"}, target="colab"), target="colab",
                             multiline=False)
    assert colab.splitlines() == ["%cd /content/nigmo-sr",
                                  "!python scripts/train_sisr.py supervised --host colab --dataset d --exp_name e"]
    cell = M.format_command(t, M.build_argv(t, {"exp_name": "e", "dataset": "d"}, target="colab"), target="colab")
    assert cell.startswith("%%bash\ncd /content/nigmo-sr\npython -u scripts/train_sisr.py supervised \\\n  --host colab")


@pytest.mark.parametrize("key", TRAINER_IDS)
def test_saved_config_reproduces_the_form(key, tmp_path):
    yaml = pytest.importorskip("yaml")
    t = M.TRAINERS_BY_KEY[key]
    base = (M.compatible_configs(t) or [None])[0]
    values = dict(M.effective_defaults(t, base), **CHANGES[key])
    data = M.config_yaml(t, values, base)
    assert "host" not in data
    path = tmp_path / "saved.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    again = M.effective_defaults(t, str(path))
    for dest, v in values.items():
        if dest != "host":
            assert again[dest] == v, dest


def test_presets_and_launcher_stay_light():
    assert "ntsc_composite_tv" in M.degrade_presets("vsr") and M.degrade_presets("sisr")
    code = ("import sys; import nigmo_sr.apps.train_launcher.app; "
            "heavy = [m for m in ('torch', 'numpy', 'PIL') if m in sys.modules]; print(heavy); sys.exit(bool(heavy))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
