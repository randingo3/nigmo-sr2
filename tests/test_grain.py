"""Grain / noise generator and the imperfect degrainer behave as described."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PIL import Image

from nigmo_sr.vsr.degradation import Clip, add_grain, degrain, degrade_clip
from nigmo_sr.vsr.degradation.clip import frame_executor
from nigmo_sr.vsr.degradation.grain import NOISE_TYPES, RESPONSES

W, H = 160, 120


def _grey(v=128, w=W, h=H):
    return Image.new("RGB", (w, h), (v, v, v))


def _arr(img):
    return np.asarray(img, np.float32)


def _noise(out, src):
    return _arr(out) - _arr(src)


@pytest.mark.parametrize("kind", NOISE_TYPES)
def test_every_type_runs_keeps_size_and_is_deterministic(kind):
    clip = Clip([_grey(), _grey(90)] * 2)
    a = add_grain(clip, noise_type=kind, strength=10, size=1.5, seed=4)
    b = add_grain(clip, noise_type=kind, strength=10, size=1.5, seed=4)
    assert [f.size for f in a] == [(W, H)] * 4
    assert [f.tobytes() for f in a] == [f.tobytes() for f in b]
    assert add_grain(clip, noise_type=kind, strength=10, size=1.5, seed=5)[0].tobytes() != a[0].tobytes()
    assert np.abs(_noise(a[0], clip[0])).mean() > 0.5


def test_strength_is_the_standard_deviation_in_levels():
    for strength in (4.0, 12.0):
        out = add_grain(Clip([_grey()]), noise_type="gaussian", strength=strength, response="flat", chroma=0.0)
        assert abs(_noise(out[0], _grey()).std() - strength) < 0.15 * strength


@pytest.mark.parametrize("response", RESPONSES)
def test_tone_response(response):
    levels = {v: add_grain(Clip([_grey(v)]), noise_type="gaussian", strength=12, response=response,
                           chroma=0.0)[0] for v in (20, 128, 235)}
    std = {v: _noise(img, _grey(v)).std() for v, img in levels.items()}
    if response == "midtones":
        assert std[128] > 1.5 * std[20] and std[128] > 1.5 * std[235]
    elif response == "shadows":
        assert std[20] > 1.5 * std[235]
    elif response in ("highlights", "shot", "multiplicative"):
        assert std[235] > 1.5 * std[20]
    else:
        assert max(std.values()) < 1.3 * min(std.values())


def test_stuck_freezes_the_pattern():
    clip = Clip([_grey()] * 3)
    def corr(stuck):
        out = add_grain(clip, noise_type="film", strength=10, response="flat", stuck=stuck)
        a, b = (_noise(out[i], clip[i]).ravel() for i in (0, 1))
        return np.corrcoef(a, b)[0, 1]
    assert abs(corr(0.0)) < 0.1
    assert 0.35 < corr(0.5) < 0.65
    assert corr(1.0) > 0.97


def test_chroma_controls_colour_noise():
    mono = _noise(add_grain(Clip([_grey()]), noise_type="gaussian", strength=10, response="flat", chroma=0.0)[0], _grey())
    assert np.abs(mono[..., 0] - mono[..., 1]).max() <= 1.0      # rounding only
    colour = _noise(add_grain(Clip([_grey()]), noise_type="gaussian", strength=10, response="flat", chroma=1.0)[0], _grey())
    assert abs(np.corrcoef(colour[..., 0].ravel(), colour[..., 1].ravel())[0, 1]) < 0.1


def test_row_and_column_structure_and_impulse_density():
    row = _noise(add_grain(Clip([_grey()]), noise_type="row", strength=10, response="flat", chroma=0.0)[0], _grey())
    assert row[..., 0].std(axis=1).max() < 0.6 and row[..., 0].std(axis=0).mean() > 5
    col = _noise(add_grain(Clip([_grey()]), noise_type="column", strength=10, response="flat", chroma=0.0)[0], _grey())
    assert col[..., 0].std(axis=0).max() < 0.6
    imp = _arr(add_grain(Clip([_grey(w=400, h=300)]), noise_type="impulse", strength=8, chroma=0.0)[0])
    hit = ((imp == 0) | (imp == 255)).all(axis=2).mean()
    assert 0.015 < hit < 0.025                                        # strength 8 -> 2% of pixels


def test_parallel_matches_serial():
    clip = Clip([_grey(v) for v in (40, 128, 200, 90)])
    def run():
        g = add_grain(clip, noise_type="film", strength=9, chroma=0.4, stuck=0.3, seed=2)
        return degrain(g, temporal_radius=1, temporal_threshold=20, motion_comp="block", spatial_threshold=8)
    serial = run()
    with ThreadPoolExecutor(4) as pool, frame_executor(pool):
        parallel = run()
    assert [f.tobytes() for f in serial] == [f.tobytes() for f in parallel]


# --------------------------------------------------------------------------- degrain
def _grainy_still(n=5, strength=10):
    return add_grain(Clip([_grey()] * n), noise_type="gaussian", strength=strength, response="flat", chroma=0.0, seed=1)


def test_degrain_removes_noise_and_zero_settings_are_identity():
    clip = _grainy_still()
    before = _noise(clip[2], _grey()).std()
    temporal = _noise(degrain(clip, temporal_radius=2, temporal_threshold=40, spatial_threshold=0)[2], _grey()).std()
    spatial = _noise(degrain(clip, temporal_radius=0, spatial_threshold=20, spatial_radius=2)[2], _grey()).std()
    assert temporal < 0.6 * before and spatial < 0.6 * before
    same = degrain(clip, temporal_radius=0, spatial_threshold=0, grain_retention=0, sharpen=0)
    assert [f.tobytes() for f in same] == [f.tobytes() for f in clip]
    kept = degrain(clip, temporal_radius=2, temporal_threshold=40, spatial_threshold=20, grain_retention=1.0)
    assert np.abs(_arr(kept[2]) - _arr(clip[2])).max() <= 1.0


def _moving_square(n=5, step=12, size=24):
    frames = []
    for i in range(n):
        a = np.full((H, W, 3), 30, np.uint8)
        rng = np.random.default_rng(7)
        tex = rng.integers(150, 255, (size, size, 3), dtype=np.uint8)           # same texture every frame
        x = 20 + i * step
        a[48:48 + size, x:x + size] = tex
        frames.append(Image.fromarray(a))
    return Clip(frames)


def _ghost(out, i=2, step=12, size=24):
    """Brightness left where the square was one frame earlier (but isn't now)."""
    x_prev = 20 + (i - 1) * step
    region = _arr(out[i])[48:48 + size, x_prev:x_prev + step]
    return float(region.mean() - 30)


def test_high_threshold_without_motion_compensation_ghosts():
    clip = _moving_square()
    low = _ghost(degrain(clip, temporal_radius=1, temporal_threshold=6, spatial_threshold=0))
    high = _ghost(degrain(clip, temporal_radius=1, temporal_threshold=120, spatial_threshold=0))
    blocks = _ghost(degrain(clip, temporal_radius=1, temporal_threshold=120, motion_comp="block", spatial_threshold=0))
    assert low < 5                 # pixels too different to be averaged
    assert high > 20               # averaged across motion: ghost trail
    assert blocks < high / 2       # block matching mostly lines the square up


def test_spatial_smoothing_wipes_texture_and_sharpen_adds_contrast():
    rng = np.random.default_rng(3)
    tex = Image.fromarray(np.clip(128 + rng.normal(0, 6, (H, W, 3)), 0, 255).astype(np.uint8))   # fine texture
    clip = Clip([tex] * 3)
    gentle = _arr(degrain(clip, temporal_radius=0, spatial_threshold=2, spatial_radius=2)[1]).std()
    waxy = _arr(degrain(clip, temporal_radius=0, spatial_threshold=30, spatial_radius=2)[1]).std()
    assert waxy < 0.5 * gentle
    edge = np.zeros((H, W, 3), np.uint8); edge[:, W // 2:] = 200
    e = Clip([Image.fromarray(edge)] * 3)
    plain = _arr(degrain(e, temporal_radius=0, spatial_threshold=0)[1])
    sharp = _arr(degrain(e, temporal_radius=0, spatial_threshold=0, sharpen=1.0)[1])
    assert sharp[:, W // 2].mean() > plain[:, W // 2].mean() + 20    # overshoot on the bright side


def test_training_preset_runs():
    frames = list(_moving_square())
    out = degrade_clip(frames, (80, 60), preset_name="grain_imperfect_degrain", seed=5)
    assert len(out) == 5 and all(f.size == (80, 60) for f in out)
    again = degrade_clip(frames, (80, 60), preset_name="grain_imperfect_degrain", seed=5)
    assert [f.tobytes() for f in out] == [f.tobytes() for f in again]
