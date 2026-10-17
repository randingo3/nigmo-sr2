"""NTSC composite round trip: the artefacts behave like real composite video."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PIL import Image

from nigmo_sr.vsr.degradation import Clip, composite_ntsc, degrade_clip
from nigmo_sr.vsr.degradation.clip import frame_executor

W, H = 240, 160


def _img(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _flat(rgb):
    return _img(np.broadcast_to(np.array(rgb, np.float32), (H, W, 3)))


def _stripes(diagonal=False, period=4.0):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    phase = (xx + yy) if diagonal else xx
    v = (np.sin(phase * 2 * np.pi / period) > 0) * 180 + 40
    return _img(np.repeat(v[..., None], 3, axis=2))


def _colourfulness(img, margin=12):
    a = np.asarray(img, np.float32)[margin:-margin, margin:-margin]
    return float(np.abs(a - a.mean(axis=2, keepdims=True)).mean())


def _diff(a, b, margin=12):
    a, b = (np.asarray(x, np.float32)[margin:-margin, margin:-margin] for x in (a, b))
    return float(np.abs(a - b).mean())


@pytest.mark.parametrize("decoder", ["1d", "2d", "3d"])
@pytest.mark.parametrize("raster", ["ntsc", "source"])
def test_flat_colours_survive(decoder, raster):
    for rgb in [(191, 191, 0), (0, 191, 191), (191, 0, 0), (40, 60, 200), (128, 128, 128)]:
        src = _flat(rgb)
        out = composite_ntsc(Clip([src] * 3), decoder=decoder, raster=raster)
        assert _diff(out[1], src, margin=20) < 3.0, (rgb, decoder, raster)


def test_dots_crawl_on_a_still_picture():
    yy, xx = np.mgrid[0:H, 0:W]
    a = np.full((H, W, 3), 110, np.float32)
    a[(xx - 120) ** 2 + (yy - 80) ** 2 < 50 ** 2] = (230, 30, 30)      # saturated disc: dots on its edge
    clip = Clip([_img(a)] * 6)
    crawl = {}
    for decoder in ("1d", "2d", "3d"):
        out = composite_ntsc(clip, decoder=decoder, raster="source")
        crawl[decoder] = _diff(out[1], out[2])                  # the pattern flips every frame...
        assert _diff(out[1], out[3]) < 1e-6, decoder           # ...and repeats every two
    assert crawl["1d"] > 0.3 and crawl["2d"] > 0.3
    # A frame comb separates a still picture exactly; only a faint residue of the decoder's chroma
    # low-pass (narrower than the encoder's) stays in luma at saturated edges, since luma is
    # composite minus the re-modulated chroma.
    assert crawl["3d"] < crawl["2d"] / 2


def test_line_comb_cleans_vertical_detail_but_not_diagonals():
    vert = Clip([_stripes()] * 3)
    diag = Clip([_stripes(diagonal=True, period=4.5)] * 3)
    one_v = _colourfulness(composite_ntsc(vert, decoder="1d", raster="source")[1])
    two_v = _colourfulness(composite_ntsc(vert, decoder="2d", raster="source")[1])
    two_d = _colourfulness(composite_ntsc(diag, decoder="2d", raster="source")[1])
    assert one_v > 15              # notch decoder: grey stripes turn into rainbows
    assert two_v < one_v / 4       # comb: vertical stripes repeat line to line, so they cancel
    assert two_d > 8               # ...but diagonals don't: rainbows


def test_options_change_the_picture_and_sizes_are_kept():
    yy, xx = np.mgrid[0:61, 0:93]
    a = np.stack([xx * 2.7, yy * 4.0, (xx + yy) * 1.6], axis=2)
    a[:, ::12] = (240, 20, 200)            # thin saturated lines: colour detail for the bandwidth to cut
    src = _img(a)
    clip = Clip([src] * 3)
    base = composite_ntsc(clip, raster="source")
    assert all(f.size == (93, 61) for f in base)
    assert all(f.size == (93, 61) for f in composite_ntsc(clip, raster="ntsc"))
    for kw in ({"chroma_bandwidth": "narrow"}, {"chroma_gain": 0.0}, {"chroma_phase": 20.0}, {"frame_phase": 1}):
        assert _diff(composite_ntsc(clip, raster="source", **kw)[1], base[1], margin=4) > 0.2, kw
    grey = composite_ntsc(clip, raster="source", chroma_gain=0.0)[1]
    assert _colourfulness(grey, margin=4) < 0.6
    assert len(composite_ntsc(Clip([src]), decoder="3d")) == 1   # no neighbours: falls back to 2D


def test_parallel_matches_serial():
    clip = Clip([_stripes(diagonal=True), _stripes(), _flat((200, 40, 40)), _stripes(period=5)])
    serial = composite_ntsc(clip, decoder="3d", raster="ntsc")
    with ThreadPoolExecutor(4) as pool, frame_executor(pool):
        parallel = composite_ntsc(clip, decoder="3d", raster="ntsc")
    assert [f.tobytes() for f in serial] == [f.tobytes() for f in parallel]


def test_training_preset_runs():
    frames = [_stripes(diagonal=True)] * 5
    out = degrade_clip(frames, (120, 80), preset_name="ntsc_composite_tv", seed=3)
    assert len(out) == 5 and all(f.size == (120, 80) for f in out)
    again = degrade_clip(frames, (120, 80), preset_name="ntsc_composite_tv", seed=3)
    assert [f.tobytes() for f in out] == [f.tobytes() for f in again]
