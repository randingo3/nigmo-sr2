"""Image Script Lab: filter specs and the script <-> controls round trip."""
import inspect

import numpy as np
import pytest
from PIL import Image, ImageFilter

from helpers import image_md5
from nigmo_sr.apps.degrade_lab.chain import CodeBlock, FilterBlock, normalize, parse_script, to_script
from nigmo_sr.apps.degrade_lab.preset_store import BUILTIN_PRESETS
from nigmo_sr.apps.degrade_lab.sandbox import run_user_script
from nigmo_sr.sisr.degradation import filters
from nigmo_sr.sisr.degradation.filter_specs import FILTER_SPECS, SPECS_BY_KEY
from nigmo_sr.sisr.degradation.presets import load_lab_scripts

EXTRA_SCRIPTS = {
    "positional + resampling enum": (
        "img = src_img\n"
        "img = img.filter(ImageFilter.GaussianBlur(1.5))\n"
        "img = degrade_chroma(img, 2.5, 'v', -1)\n"
        "img = img.resize((40, 30), Image.Resampling.LANCZOS)  # shrink\n"
        "out_img = img.resize((80, 60))\n"),
    "direct from src_img": "out_img = apply_echo_effect(src_img, echo_radius=5, echo_opacity=1.0)\n",
    "custom code in the middle": (
        "img = src_img\nimg = jpeg_roundtrip(img, quality=40)\n"
        "img = ImageOps.autocontrast(img.convert('RGB'), cutoff=1)\n"
        "img = vertical_smear(img, radius=2)\nout_img = img\n"),
    "process function": (
        "def process(src):\n    img = src.filter(ImageFilter.BoxBlur(2))\n    return jpeg_roundtrip(img, quality=50)\n"),
    "multiline call + labels": (
        "# header comment\nimg = src_img\n\n#sharpen\nimg = img.filter(\n    ImageFilter.UnsharpMask(radius=1, percent=200, threshold=0)\n)\n"
        "#img = img.filter(ImageFilter.MedianFilter(size=5))\n#trailing note\nout_img = img\n#the end\n"),
}

ALL_SCRIPTS = {**{f"builtin:{k}": v for k, v in BUILTIN_PRESETS.items()},
               **{f"user:{k}": v for k, v in load_lab_scripts().items()},
               **{f"extra:{k}": v for k, v in EXTRA_SCRIPTS.items()}}


def _img():
    rng = np.random.RandomState(0)
    return Image.fromarray(rng.randint(0, 256, (24, 32, 3)).astype(np.uint8)).resize((96, 72), Image.BICUBIC)


# ------------------------------------------------------------------ specs

@pytest.mark.parametrize("spec", [s for s in FILTER_SPECS if s.kind == "call"], ids=lambda s: s.key)
def test_call_spec_matches_function_signature(spec):
    sig = list(inspect.signature(getattr(filters, spec.func)).parameters.values())[1:]
    assert [p.name for p in sig] == [p.name for p in spec.params], "param order drives positional-arg parsing"
    for p, ps in zip(sig, spec.params):
        assert p.default == pytest.approx(ps.default), f"{spec.key}.{p.name} default must match the function"


@pytest.mark.parametrize("spec", FILTER_SPECS, ids=lambda s: s.key)
def test_spec_ranges_are_sane(spec):
    for p in spec.params:
        if p.kind == "choice":
            assert p.default in p.choices
        else:
            assert p.min <= p.default <= p.max and p.step > 0


def test_pil_spec_defaults_match_pillow():
    assert ImageFilter.GaussianBlur().radius == SPECS_BY_KEY["gaussian_blur"].param("radius").default
    um = ImageFilter.UnsharpMask()
    for name in ("radius", "percent", "threshold"):
        assert getattr(um, name) == SPECS_BY_KEY["unsharp_mask"].param(name).default
    assert ImageFilter.MedianFilter().size == SPECS_BY_KEY["median"].param("size").default


# ------------------------------------------------------------------ round trip

@pytest.mark.parametrize("name", sorted(ALL_SCRIPTS))
def test_regenerated_script_is_stable(name):
    once = normalize(ALL_SCRIPTS[name])
    assert normalize(once) == once


@pytest.mark.parametrize("name", sorted(ALL_SCRIPTS))
def test_regenerated_script_renders_identically(name):
    script = ALL_SCRIPTS[name]
    img = _img()
    expected, _ = run_user_script(img, script)
    actual, _ = run_user_script(img, normalize(script))
    assert image_md5(actual) == image_md5(expected)


def test_parse_details():
    c = parse_script(ALL_SCRIPTS["extra:multiline call + labels"])
    vis = c.visible
    assert [type(b).__name__ for b in vis] == ["FilterBlock", "FilterBlock"]
    assert vis[0].spec_key == "unsharp_mask" and vis[0].label == ["sharpen"] and vis[0].enabled
    assert vis[1].spec_key == "median" and not vis[1].enabled and vis[1].params["size"] == 5
    assert c.trailing == ["the end"] and c.is_linear

    c = parse_script(ALL_SCRIPTS["extra:positional + resampling enum"])
    blur, chroma, small, big = c.visible
    assert blur.params["radius"] == 1.5 and chroma.params == {"blur_radius": 2.5, "axis": "v", "shift": -1}
    assert small.params["resample"] == "lanczos" and small.inline_comment == " shrink"
    assert big.params["resample"] == "bicubic" and "resample" not in big.present  # Pillow default, not written

    assert not parse_script(ALL_SCRIPTS["extra:custom code in the middle"]).is_linear
    assert isinstance(parse_script(ALL_SCRIPTS["extra:process function"]).visible[0], CodeBlock)
    with pytest.raises(SyntaxError):
        parse_script("img = (src_img\n")


# ------------------------------------------------------------------ edits from the Controls tab

def test_control_edits_produce_working_scripts():
    script = load_lab_scripts()["extreme1"]
    c = parse_script(script)
    img = _img()
    n = len(c.visible)

    c.visible[0].set_param("saturation_boost", 2.5)       # slider
    c.visible[7].enabled = True                             # re-enable the commented-out emboss
    c.move(0, 3)                                            # drag
    c.duplicate(1)
    c.remove(n)                                             # last unsharp mask
    added = c.add_filter("halo", {"strength": 0.3})
    assert c.visible[-1] is added and len(c.visible) == n + 1

    out, _ = run_user_script(img, to_script(c))
    # extreme1 downscales by 2 with resize_for_degrade (a fixed 720x540 resize before nigmo-sr 7dfb1ba)
    assert out.size == (round(img.width / 2), round(img.height / 2))
    reparsed = parse_script(to_script(c))
    assert [b.signature() for b in reparsed.visible] == [b.signature() for b in parse_script(to_script(reparsed)).visible]
    assert reparsed.visible[4].params["saturation_boost"] == 2.5  # moved to 3, then shifted by the duplicate


def test_disabling_a_block_equals_removing_it():
    script = "img = src_img\nimg = jpeg_roundtrip(img, quality=30)\nimg = vertical_smear(img, radius=3)\nout_img = img\n"
    c = parse_script(script)
    c.visible[1].enabled = False
    text = to_script(c)
    assert "#img = vertical_smear(img, radius=3)" in text
    img = _img()
    expected, _ = run_user_script(img, "out_img = jpeg_roundtrip(src_img, quality=30)\n")
    assert image_md5(run_user_script(img, text)[0]) == image_md5(expected)


def test_every_spec_can_be_added_and_run():
    img = _img()
    for spec in FILTER_SPECS:
        c = parse_script("img = src_img\nout_img = img\n")
        c.add_filter(spec.key, {"width": 48, "height": 36} if spec.key == "resize" else None)
        assert isinstance(c.visible[0], FilterBlock)
        out, _ = run_user_script(img, to_script(c))
        assert isinstance(out, Image.Image), spec.key


def test_filter_added_after_an_out_img_filter_is_applied():
    # extreme1-style ending: the last filter writes straight to out_img
    script = "img = src_img\nimg = jpeg_roundtrip(img, quality=40)\nout_img = img.filter(ImageFilter.GaussianBlur(radius=1))\n"
    c = parse_script(script)
    assert c.is_linear
    c.add_filter("vertical_smear", {"radius": 3})
    text = to_script(c)
    assert text.strip().endswith("out_img = img")
    img = _img()
    expected, _ = run_user_script(img, script.replace("out_img = img.filter", "img = img.filter") + "out_img = vertical_smear(img, radius=3)\n")
    assert image_md5(run_user_script(img, text)[0]) == image_md5(expected)


def test_script_print_is_captured_per_call():
    out, captured = run_user_script(_img(), "print('hello', 3)\nout_img = src_img\n")
    assert captured == "hello 3\n"


@pytest.mark.parametrize("name", sorted(n for n in ALL_SCRIPTS if parse_script(ALL_SCRIPTS[n]).is_linear))
def test_incremental_preview_matches_full_render(name):
    from nigmo_sr.apps.degrade_lab.preview import StepCache, linear_steps
    c = parse_script(ALL_SCRIPTS[name])
    img, cache = _img(), StepCache()
    full, _ = run_user_script(img, to_script(c))
    first, ran = cache.render(img, linear_steps(c))
    assert image_md5(first) == image_md5(full) and ran == len(linear_steps(c))
    blocks = [b for b in c.visible if isinstance(b, FilterBlock) and b.enabled]
    if blocks:  # tweak the last filter: only that step re-runs, result still exact
        last = blocks[-1]
        p = last.spec.params[0]
        cur = last.params[p.name]
        new = next(ch for ch in p.choices if ch != cur) if p.kind == "choice" else (p.max if cur != p.max else p.min)
        last.set_param(p.name, new)
        if last.spec_key == "resize":
            last.set_param("width", 40)
        again, ran = cache.render(img, linear_steps(c))
        assert ran == 1
        assert image_md5(again) == image_md5(run_user_script(img, to_script(c))[0])
