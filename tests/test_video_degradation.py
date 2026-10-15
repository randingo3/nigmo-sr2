"""Video degradation: Clip, temporal filters, preset pipeline, Video Script Lab plumbing."""
import importlib.util
import inspect
import shutil

import numpy as np
import pytest
from PIL import Image, ImageFilter

from helpers import image_md5
from nigmo_sr.apps.degrade_lab.chain import normalize, parse_script, to_script
from nigmo_sr.apps.degrade_lab.preset_store import BUILTIN_PRESETS
from nigmo_sr.apps.degrade_lab.sandbox import run_user_script
from nigmo_sr.apps.video_lab.dialect import VIDEO, image_script_to_video
from nigmo_sr.apps.video_lab.export import chain_to_steps
from nigmo_sr.apps.video_lab.sandbox import run_video_script, run_video_step
from nigmo_sr.sisr.degradation import filters
from nigmo_sr.sisr.degradation.presets import load_lab_scripts as load_image_lab_scripts
from nigmo_sr.vsr.degradation import Clip, degrade_clip, load_training_presets, micro_shimmer, mpeg2_compress, temporal
from nigmo_sr.vsr.degradation.filter_specs import TEMPORAL_SPECS, VIDEO_FILTER_SPECS
from nigmo_sr.vsr.degradation.pipeline import run_video_preset
from nigmo_sr.vsr.degradation.presets import load_lab_scripts

HAS_AV = importlib.util.find_spec("av") is not None
HAS_FFMPEG = shutil.which("ffmpeg") is not None


def _panning_clip(n=8, w=64, h=48, seed=0):
    rng = np.random.RandomState(seed)
    big = np.asarray(Image.fromarray(rng.randint(0, 256, (h // 4 + 8, w // 4 + 8, 3)).astype(np.uint8))
                     .resize((w + 2 * n, h + 2 * n), Image.BICUBIC))
    return Clip(Image.fromarray(np.ascontiguousarray(big[i:i + h, 2 * i:2 * i + w])) for i in range(n))


def _static_clip(n=6, w=64, h=48):
    return Clip(_panning_clip(1, w, h)[0].copy() for _ in range(n))


def _psnr(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return 10 * np.log10(255 ** 2 / max(np.mean((a - b) ** 2), 1e-12))


def _same(c1, c2):
    return len(c1) == len(c2) and all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(c1, c2))


# ------------------------------------------------------------------ Clip

def test_image_filters_apply_per_frame():
    clip = _panning_clip()
    out, _ = run_video_script(clip, "clip = src_clip\nclip = degrade_chroma(clip, blur_radius=2.0, axis='v', shift=1)\n"
                                     "clip = clip.filter(ImageFilter.GaussianBlur(radius=1))\n"
                                     "out_clip = clip.resize((32, 24), Image.BILINEAR)\n")
    expected = [filters.degrade_chroma(f, 2.0, "v", 1).filter(ImageFilter.GaussianBlur(radius=1)).resize((32, 24), Image.BILINEAR)
                for f in clip]
    assert _same(out, expected) and out.size == (32, 24)
    assert clip.convert("L").mode == "L"  # other Image methods forward per frame


# ------------------------------------------------------------------ micro shimmer

def test_micro_shimmer_basics():
    clip = _panning_clip()
    assert _same(micro_shimmer(clip, amplitude=0, gain_jitter=0), clip)       # exact identity at zero strength
    a, b = micro_shimmer(clip, seed=4), micro_shimmer(clip, seed=4)
    assert _same(a, b) and not _same(a, micro_shimmer(clip, seed=5))
    for src, out in zip(clip, a):  # only fine detail moves: the low-frequency image is preserved
        assert _psnr(src.filter(ImageFilter.GaussianBlur(3)), out.filter(ImageFilter.GaussianBlur(3))) > 38


def test_micro_shimmer_is_temporal():
    static = _static_clip()
    out = micro_shimmer(static, amplitude=0.6, gain_jitter=0.2, seed=1)
    assert not all(np.array_equal(np.asarray(out[0]), np.asarray(f)) for f in out[1:])  # frames now differ
    def frame_to_frame(c):
        return np.mean([np.abs(np.asarray(x, float) - np.asarray(y, float)).mean() for x, y in zip(c, c[1:])])
    calm = micro_shimmer(static, amplitude=0.6, gain_jitter=0.2, persistence=0.95, seed=1)
    assert frame_to_frame(calm) < frame_to_frame(out)  # persistence slows the flicker


# ------------------------------------------------------------------ MPEG-2

BACKENDS = [b for b, ok in (("pyav", HAS_AV), ("ffmpeg", HAS_FFMPEG)) if ok]


@pytest.mark.parametrize("backend", BACKENDS)
def test_mpeg2_round_trip(backend, monkeypatch):
    monkeypatch.setattr(temporal, "MPEG2_BACKEND", backend)
    clip = Clip(f.crop((0, 0, 63, 47)) for f in _panning_clip(13))  # odd size on purpose
    good, bad = mpeg2_compress(clip, qscale=2), mpeg2_compress(clip, qscale=31)
    assert len(good) == len(clip) and good.size == (63, 47)
    assert np.mean([_psnr(a, b) for a, b in zip(clip, good)]) > np.mean([_psnr(a, b) for a, b in zip(clip, bad)]) + 2
    assert _same(mpeg2_compress(clip, qscale=12), mpeg2_compress(clip, qscale=12))


@pytest.mark.skipif(not HAS_AV, reason="PyAV not installed")
def test_mpeg2_no_motion_search_hurts_moving_video():
    clip = _panning_clip(16, 128, 96)
    q = lambda me: np.mean([_psnr(a, b) for a, b in zip(clip, mpeg2_compress(clip, qscale=16, motion_est=me))])
    assert q("zero") < q("epzs")


# ------------------------------------------------------------------ preset pipeline (training API)

@pytest.mark.parametrize("name", sorted(load_training_presets()))
def test_training_presets(name):
    hr = _panning_clip(5, 96, 64)
    lr = degrade_clip(hr, (48, 32), preset_name=name, seed=3)
    assert len(lr) == 5 and all(f.size == (48, 32) for f in lr)
    assert _same(lr, degrade_clip(hr, (48, 32), preset_name=name, seed=3))


def test_per_frame_ops_are_sampled_once_per_clip():
    presets = {"p": {"steps": [{"op": "gaussian_blur", "radius": (0.5, 2.0), "probability": 1.0},
                               {"op": "jpeg", "quality": (20, 60), "probability": 1.0},
                               {"op": "chroma", "blur_radius": (1.0, 3.0), "axis": ["h", "v"], "shift": (-2, 2), "probability": 1.0}]}}
    lr = degrade_clip(_static_clip(), (32, 24), preset_name="p", seed=9, presets=presets)
    assert all(np.array_equal(np.asarray(lr[0]), np.asarray(f)) for f in lr[1:])


def test_unknown_op_raises():
    with pytest.raises(ValueError):
        degrade_clip(_static_clip(2), (32, 24), preset_name="p", presets={"p": {"steps": [{"op": "nope"}]}})


# ------------------------------------------------------------------ specs

@pytest.mark.parametrize("spec", TEMPORAL_SPECS, ids=lambda s: s.key)
def test_temporal_spec_matches_function(spec):
    sig = list(inspect.signature(temporal.TEMPORAL_FILTERS[spec.func]).parameters.values())[1:]
    assert [p.name for p in sig] == [p.name for p in spec.params]
    for p, ps in zip(sig, spec.params):
        assert p.default == pytest.approx(ps.default)


# ------------------------------------------------------------------ Video Script Lab plumbing

VIDEO_SCRIPTS = dict(load_lab_scripts())


@pytest.mark.parametrize("name", sorted(VIDEO_SCRIPTS))
def test_video_lab_scripts_round_trip(name):
    script = VIDEO_SCRIPTS[name]
    once = normalize(script, VIDEO)
    assert normalize(once, VIDEO) == once
    clip = _panning_clip(6, 96, 64)
    assert _same(run_video_script(clip, script)[0], run_video_script(clip, once)[0])
    assert parse_script(script, VIDEO).is_linear


IMAGE_SCRIPTS = {**BUILTIN_PRESETS, **load_image_lab_scripts()}


@pytest.mark.parametrize("name", sorted(IMAGE_SCRIPTS))
def test_imported_image_presets_run_per_frame(name):
    image_script = IMAGE_SCRIPTS[name]
    video_script = image_script_to_video(image_script)
    assert "img" not in video_script.replace("ImageFilter", "").replace("Image", "") or "src_img" not in video_script
    if not parse_script(image_script).is_linear:
        return  # custom code may use Pillow functions that don't take clips
    clip = _panning_clip(3, 96, 72)
    out, _ = run_video_script(clip, video_script)
    expected = [run_user_script(f, image_script)[0] for f in clip]
    assert [image_md5(o) for o in out] == [image_md5(e) for e in expected]


def test_export_reproduces_the_lab_render():
    script = ("clip = src_clip\nclip = clip.filter(ImageFilter.GaussianBlur(radius=0.8))\n"
              "clip = clip.filter(ImageFilter.UnsharpMask(radius=1.5, percent=120, threshold=1))\n"
              "clip = clip.resize((48, 36), Image.BILINEAR)\n"
              "clip = degrade_chroma(clip, blur_radius=1.5, axis='h', shift=1)\n"
              "clip = clip.filter(ImageFilter.MedianFilter(size=3))\n"
              "#clip = jpeg_roundtrip(clip, quality=10)\n"
              "clip = mpeg2_compress(clip, qscale=14, gop=6, bframes=1, motion_est='zero')\nout_clip = clip\n")
    chain = parse_script(script, VIDEO)
    steps, warnings = chain_to_steps(chain)
    assert [s["op"] for s in steps] == ["gaussian_blur", "unsharp_mask", "resize", "chroma", "median", "mpeg2"]
    assert not warnings
    clip = _panning_clip(7, 96, 72)
    lab, _ = run_video_script(clip, script)
    trained, _ = run_video_preset(clip, "x", presets={"x": {"steps": steps}})
    assert _same(lab, trained)


def test_incremental_video_preview_matches_full_render():
    from nigmo_sr.apps.degrade_lab.preview import StepCache, linear_steps
    chain = parse_script(VIDEO_SCRIPTS["SD tape + MPEG-2"], VIDEO)
    clip = _panning_clip(6, 96, 64)
    cache = StepCache(run_step=run_video_step)
    first, ran = cache.render(clip, linear_steps(chain))
    assert _same(first, run_video_script(clip, to_script(chain))[0]) and ran == len(linear_steps(chain))
    chain.visible[-1].set_param("qscale", 25)
    again, ran = cache.render(clip, linear_steps(chain))
    assert ran == 1 and _same(again, run_video_script(clip, to_script(chain))[0])


@pytest.mark.skipif(not HAS_AV, reason="PyAV not installed")
def test_video_io_round_trip(tmp_path):
    from nigmo_sr.apps.video_lab.video_io import probe, read_segment, save_frames, save_video
    clip = _panning_clip(20, 64, 48)
    for name in ("a.mkv", "b.avi"):
        save_video(clip, str(tmp_path / name), fps=25)
        info = probe(str(tmp_path / name))
        assert (info.width, info.height, info.frames) == (64, 48, 20)
        assert _same(read_segment(info, 7, 5), clip[7:12])
    save_frames(clip, str(tmp_path / "seq"))
    info = probe(str(tmp_path / "seq"))
    assert info.kind == "frames" and _same(read_segment(info, 3, 4), clip[3:7])


def _fast_pan(n=24, w=192, h=144, speed=8):
    # image-like texture (noise upsampled 8x) panning fast enough to need real motion search
    rng = np.random.RandomState(0)
    big = np.asarray(Image.fromarray(rng.randint(0, 256, (90, 120, 3)).astype(np.uint8)).resize((960, 720), Image.BICUBIC))
    return Clip(Image.fromarray(np.ascontiguousarray(big[100:100 + h, 10 + speed * i:10 + speed * i + w])) for i in range(n))


@pytest.mark.skipif(not HAS_AV, reason="PyAV not installed")
def test_mpeg2_bitrate_cap_amplifies_motion_problems():
    clip = _fast_pan()
    q = lambda **kw: np.mean([_psnr(a, b) for a, b in zip(clip, mpeg2_compress(clip, **kw))])
    starved = q(bitrate_bpp=0.15)
    assert q(bitrate_bpp=0.6) > starved + 2            # the cap really constrains quality
    for kw in (dict(motion_est="zero"), dict(me_range=4), dict(mv_penalty=16.0), dict(interlaced=True)):
        assert q(bitrate_bpp=0.15, **kw) < starved - 1, kw   # each option makes motion handling worse
    assert _same(mpeg2_compress(clip, bitrate_bpp=0.1, me_range=4, mv_penalty=4.0),
                 mpeg2_compress(clip, bitrate_bpp=0.1, me_range=4, mv_penalty=4.0))


@pytest.mark.parametrize("backend", BACKENDS)
def test_mpeg2_new_options_run_on_every_backend(backend, monkeypatch):
    monkeypatch.setattr(temporal, "MPEG2_BACKEND", backend)
    clip = Clip(f.crop((0, 0, 63, 47)) for f in _panning_clip(9))
    for kw in (dict(bitrate_bpp=0.05), dict(bitrate_bpp=0.5, interlaced=True), dict(me_range=2, mv_penalty=8.0)):
        out = mpeg2_compress(clip, **kw)
        assert len(out) == len(clip) and out.size == (63, 47)


def test_mpeg2_options_reach_the_encoder():
    opts = temporal._mpeg2_options(12, 15, 2, "epzs", bitrate_bpp=0.2, me_range=6, mv_penalty=4.0, interlaced=True,
                                   width=320, height=240)
    assert opts["b"] == opts["maxrate"] == str(int(0.2 * 320 * 240 * 25)) and opts["qmax"] == "31"
    assert opts["me_range"] == "6" and opts["mepc"] == "1024" and opts["flags"] == "+ildct+ilme"
    fixed = temporal._mpeg2_options(12, 15, 2, "epzs")
    assert fixed["qmin"] == fixed["qmax"] == "12" and not {"b", "me_range", "mepc", "flags"} & set(fixed)
