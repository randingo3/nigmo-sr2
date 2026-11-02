"""ghost_layer (ported from nigmo-sr 7dfb1ba): shifted self-overlay, its training step and presets."""
import numpy as np
import pytest
from PIL import Image

from nigmo_sr.apps.degrade_lab.sandbox import IMAGE_FILTERS, run_user_script
from nigmo_sr.sisr.degradation.filters import ghost_layer
from nigmo_sr.sisr.degradation.pipeline import STEP_HANDLERS, run_preset
from nigmo_sr.sisr.degradation.presets import load_lab_scripts, load_training_presets
from nigmo_sr.vsr.degradation.filter_specs import EXPORT_OPS


def _bar(w=64, h=32, x=20, value=200, bg=30):
    a = np.full((h, w, 3), bg, np.uint8)
    a[:, x:x + 4] = value
    return Image.fromarray(a)


def _cols(img):
    return np.asarray(img, np.float32)[..., 0].mean(0)


def test_positive_x_shift_puts_the_ghost_to_the_right():
    out = _cols(ghost_layer(_bar(), x_shift=10, y_shift=0, opacity=0.5))
    assert out[20:24].min() > 30 + 0.4 * 170          # original bar kept (half-blended with background)
    assert np.allclose(out[30:34], 30 + 0.5 * 170, atol=1)   # ghost 10 px to the right at half strength
    assert np.allclose(out[10:14], 30, atol=0.5)          # nothing to the left


def test_negative_y_shift_puts_the_ghost_above():
    a = np.full((40, 16, 3), 20, np.uint8)
    a[25:28] = 220
    rows = np.asarray(ghost_layer(Image.fromarray(a), x_shift=0, y_shift=-6, opacity=1.0), np.float32)[..., 0].mean(1)
    assert np.allclose(rows[19:22], 220, atol=1)


def test_opacity_and_out_of_frame_shifts_are_identity():
    img = _bar()
    for kw in ({"opacity": 0.0}, {"x_shift": 64}, {"y_shift": -32}):
        assert ghost_layer(img, **kw).tobytes() == img.tobytes(), kw


def test_blend_modes():
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 256, (24, 24, 3), dtype=np.uint8))
    base = np.asarray(img, np.int16)
    dark = np.asarray(ghost_layer(img, x_shift=2.5, opacity=1.0, blend_mode="darken"), np.int16)
    light = np.asarray(ghost_layer(img, x_shift=2.5, opacity=1.0, blend_mode="LIGHTEN"), np.int16)
    assert (dark <= base).all() and (light >= base).all()
    with pytest.raises(ValueError, match="blend_mode"):
        ghost_layer(img, blend_mode="screen")


def test_fractional_shift_is_subpixel():
    whole = _cols(ghost_layer(_bar(value=255, bg=0), x_shift=10, opacity=1.0))
    half = _cols(ghost_layer(_bar(value=255, bg=0), x_shift=10.5, opacity=1.0))
    assert 0 < half[30] < whole[30] and 0 < half[34] < 255      # edges soften by half a pixel


def test_registered_everywhere():
    assert IMAGE_FILTERS["ghost_layer"] is ghost_layer
    assert "ghost_layer" in STEP_HANDLERS and "ghost_layer" in EXPORT_OPS
    out, _ = run_user_script(_bar(), "out_img = ghost_layer(src_img, x_shift=3.5, y_shift=0, opacity=0.25, blend_mode='lighten')\n")
    assert out.size == (64, 32)


@pytest.mark.parametrize("name", ["Dbox1", "dvd1"])
def test_training_presets_with_ghost_layer_run(name):
    preset = load_training_presets()[name]
    assert any(step["op"] == "ghost_layer" for step in preset["steps"])
    rng = np.random.default_rng(1)
    hr = Image.fromarray(rng.integers(0, 256, (96, 128, 3), dtype=np.uint8))
    lr, log = run_preset(hr, preset_name=name, out_size=(64, 48))
    assert lr.size == (64, 48)


@pytest.mark.parametrize("name", ["Dbox1", "dvd1"])
def test_lab_presets_with_ghost_layer_run(name):
    script = load_lab_scripts()[name]
    assert "ghost_layer(" in script
    out, _ = run_user_script(Image.new("RGB", (128, 96), (90, 60, 40)), script)
    assert out.size == (64, 48)
