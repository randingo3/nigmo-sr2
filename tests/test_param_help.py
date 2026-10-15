"""Every lab parameter has a hover description, and the popup highlights the right end."""
import pytest

from nigmo_sr.apps.degrade_lab.param_tips import tip_lines
from nigmo_sr.sisr.degradation.param_help import IMAGE_PARAM_HELP
from nigmo_sr.vsr.degradation.filter_specs import VIDEO_FILTER_SPECS, VIDEO_SPECS_BY_KEY
from nigmo_sr.vsr.degradation.param_help import TEMPORAL_PARAM_HELP

ALL_PARAMS = [(s, p) for s in VIDEO_FILTER_SPECS for p in s.params]
NO_DIRECTION = {"seed"}  # any value is as good as another


@pytest.mark.parametrize("spec,param", ALL_PARAMS, ids=[f"{s.key}.{p.name}" for s, p in ALL_PARAMS])
def test_every_param_has_help(spec, param):
    h = param.help
    assert h is not None and h.text
    if param.kind == "choice":
        for choice in param.choices:
            assert h.mark(choice), f"{spec.key}.{param.name}: no description for option {choice!r}"
    elif param.name not in NO_DIRECTION:
        assert h.low and h.high
        for value, _ in h.marks:
            assert param.min <= float(value) <= param.max
        if h.pivot is not None:
            assert param.min < h.pivot < param.max


def test_help_tables_only_name_real_params():
    for table in (IMAGE_PARAM_HELP, TEMPORAL_PARAM_HELP):
        for key, params in table.items():
            names = {p.name for p in VIDEO_SPECS_BY_KEY[key].params}
            assert set(params) <= names, (key, set(params) - names)


def _param(key, name):
    return VIDEO_SPECS_BY_KEY[key].param(name)


def _active(lines):
    return [text for text, role in lines if role == "active"]


def test_slider_highlights_the_end_the_value_is_on():
    p = _param("mpeg2", "bitrate_bpp")
    low = _active(tip_lines(p, 0.1, "0.1"))
    high = _active(tip_lines(p, 0.8, "0.8"))
    assert len(low) == 1 and low[0].startswith("◀ Low")
    assert len(high) == 1 and high[0].startswith("▶ High")


def test_special_value_replaces_the_ends():
    lines = tip_lines(_param("mpeg2", "bitrate_bpp"), 0.0, "0")
    assert _active(lines) == ["▸ Off: the fixed quantizer is used instead."]
    assert sum(text.startswith(("◀", "▶")) for text, _ in lines) == 2  # still listed, just not highlighted


def test_pivot_splits_signed_sliders_at_zero():
    p = _param("lighten_bloom", "strength")       # range -20..5: the middle (-7.5) would be wrong
    assert _active(tip_lines(p, -2.0, "-2"))[0].startswith("◀ Low")
    assert _active(tip_lines(p, 1.0, "1"))[0].startswith("▶ High")
    assert _active(tip_lines(p, 0.0, "0")) == ["▸ No change."]


def test_choice_highlights_the_current_option():
    lines = tip_lines(_param("mpeg2", "interlaced"), True, "True")
    assert len(_active(lines)) == 1 and _active(lines)[0].startswith("▸ True: Field DCT")
    lines = tip_lines(_param("mpeg2", "motion_est"), "zero", "zero")
    assert _active(lines)[0].startswith("▸ zero: No search")
