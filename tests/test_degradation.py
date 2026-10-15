"""Degradation pipeline determinism + Image Script Lab compiler round-trips."""
import numpy as np
import pytest
from PIL import Image

import impl
from helpers import image_md5


def _hr(size=96, seed=0):
    rng = np.random.RandomState(seed)
    base = rng.randint(0, 256, size=(size // 6, size // 6, 3)).astype(np.uint8)
    return Image.fromarray(base).resize((size, size), Image.BICUBIC)


def test_degrade_from_hr_is_seeded(fixture_store):
    hr = _hr()
    out = {str(s): image_md5(impl.degrade_from_hr(hr, (48, 48), s)) for s in (0, 1, 1234)}
    assert impl.degrade_from_hr(hr, (48, 48), 1) is not None
    assert out["1"] == image_md5(impl.degrade_from_hr(hr, (48, 48), 1)), "same seed must give same LR"
    fixture_store.check("degrade_from_hr", out)


@pytest.mark.parametrize("preset", sorted(impl.training_presets()))
def test_each_training_preset(preset, fixture_store):
    out = impl.degrade_with_preset(_hr(seed=3), (48, 48), preset, seed=7)
    assert out.size == (48, 48)
    fixture_store.check(f"preset:{preset}", image_md5(out))


ALL_OPS = [
    {"op": "gaussian_blur", "radius": 1.2},
    {"op": "unsharp_mask", "radius": 1.5, "percent": 220.0, "threshold": 0},
    {"op": "lighten_bloom", "blur_radius": 1.4, "strength": -3.0},
    {"op": "echo", "echo_radius": 9, "echo_opacity": 0.6, "darken_opacity": 0.1},
    {"op": "emboss", "direction": "right", "strength": 0.7},
    {"op": "directional_halo", "direction": "left", "blur_radius": 1.5, "strength": 0.4},
    {"op": "resize", "scale_factor": 2, "resample": "bicubic"},
    {"op": "resize", "size": [40, 30], "resample": "box"},
    {"op": "chroma", "blur_radius": 2.5, "axis": "v", "shift": -1},
    {"op": "chroma_overshoot", "edge_threshold": 40, "edge_radius": 3.0, "saturation_boost": 2.5},
    {"op": "chromatic_aberration", "channel": "g", "axis": "x", "strength": 1.2},
    {"op": "vertical_smear", "radius": 2},
    {"op": "horizontal_smear", "radius": 3},
    {"op": "jpeg", "quality": 37.6},
]


def test_apply_step_every_op(fixture_store):
    img = _hr(64, seed=9)
    out = {}
    for i, step in enumerate(ALL_OPS):
        res, log = impl.apply_step(img, dict(step))
        out[f"{i}:{step['op']}"] = {"img": image_md5(res), "log": log}
    res, log = impl.apply_step(img, {"op": "resize", "scale_factor": 2, "resample": "lanczos"}, out_size=(20, 24))
    out["resize_out_size"] = {"img": image_md5(res), "log": log}
    fixture_store.check("apply_step", out)


def test_filters(fixture_store):
    f = impl.filters()
    img = _hr(64, seed=5)
    res = {
        "echo": f.apply_echo_effect(img, echo_radius=5, echo_opacity=0.8, darken_opacity=0.2),
        "bloom": f.apply_lighten_bloom(img, blur_radius=1.5, strength=1.0),
        "chroma": f.degrade_chroma(img, blur_radius=2.0, axis="h", shift=2),
        "overshoot": f.apply_chroma_overshoot(img, edge_threshold=30, edge_radius=2.0, saturation_boost=1.5),
        "vsmear": f.vertical_smear(img, radius=2),
        "hsmear": f.horizontal_smear(img, radius=2),
        "jpeg": f.jpeg_roundtrip(img, quality=40),
        "emboss": f.directional_emboss(img, direction="left", strength=0.6),
        "halo": f.directional_halo(img, direction="right", blur_radius=1.8, shift=2.0, strength=0.5, clip_value=24.0),
        "ca": f.apply_chromatic_aberration(img, channel="b", axis="x", strength=2.0),
        "resize": f.resize_for_degrade(img, scale_factor=2, resample="lanczos"),
    }
    fixture_store.check("filters", {k: image_md5(v) for k, v in res.items()})


def test_lab_script_compiler(fixture_store):
    out = {}
    for name, script in sorted(impl.lab_scripts().items()):
        steps, warnings = impl.script_to_degrade_steps(script)
        out[name] = {
            "steps": steps,
            "warnings": warnings,
            "entry": impl.format_degrade_preset_entry(name, "desc", steps),
        }
    fixture_store.check("lab_compiler", out)
