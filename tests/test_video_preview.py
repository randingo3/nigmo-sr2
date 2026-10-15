"""Video Script Lab preview speedups: parallel frames, cancellation, exact segment seeking."""
import importlib.util
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PIL import Image

from nigmo_sr.apps.video_lab.sandbox import run_video_script
from nigmo_sr.vsr.degradation.clip import Clip, RenderCancelled, frame_executor, map_frames

HAS_AV = importlib.util.find_spec("av") is not None


def _clip(n=8, w=96, h=64, seed=0):
    rng = np.random.default_rng(seed)
    return Clip(Image.fromarray((rng.random((h, w, 3)) * 255).astype(np.uint8)) for _ in range(n))


SCRIPT = """clip = src_clip
clip = clip.filter(ImageFilter.GaussianBlur(radius=1.5))
clip = degrade_chroma(clip, blur_radius=2.0, axis='h', shift=2)
clip = apply_echo_effect(clip, echo_radius=4, echo_opacity=1.2, darken_opacity=0.35)
clip = clip.resize((80, 48), Image.BILINEAR)
clip = micro_shimmer(clip, amplitude=0.6, persistence=0.5, seed=3)
out_clip = clip
"""


def test_parallel_frames_match_serial_exactly():
    src = _clip()
    serial, _ = run_video_script(src, SCRIPT)
    with ThreadPoolExecutor(4) as pool, frame_executor(pool):
        parallel, _ = run_video_script(src, SCRIPT)
    assert [f.tobytes() for f in serial] == [f.tobytes() for f in parallel]


def test_map_frames_keeps_order_and_is_serial_by_default():
    seen = []
    assert map_frames(lambda x: seen.append(threading.get_ident()) or x * 2, range(5)) == [0, 2, 4, 6, 8]
    assert set(seen) == {threading.get_ident()}
    with ThreadPoolExecutor(3) as pool, frame_executor(pool):
        assert map_frames(lambda x: x * 2, range(50)) == list(range(0, 100, 2))


def test_cancel_stops_between_frames():
    calls = []
    stop = threading.Event()

    def slow(x):
        calls.append(x)
        if x == 2:
            stop.set()
        return x

    with frame_executor(None, stop.is_set), pytest.raises(RenderCancelled):
        map_frames(slow, range(10))
    assert calls == [0, 1, 2]
    with frame_executor(None, lambda: True), pytest.raises(RenderCancelled):
        run_video_script(_clip(), SCRIPT)


# --------------------------------------------------------------------------- segment seeking
def _write_numbered(path, fmt, codec, n=120, w=160, h=96, opts=None):
    """Frame i has i % 16 and i // 16 as the brightness of two flat blocks (robust to lossy codecs)."""
    import av
    with av.open(str(path), "w", format=fmt) as c:
        s = c.add_stream(codec, rate=25)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        s.options = opts or {}
        for i in range(n):
            a = np.full((h, w, 3), 128, np.uint8)
            a[:48, :48], a[:48, 64:112] = (i % 16) * 16, (i // 16) * 16
            for p in s.encode(av.VideoFrame.from_ndarray(a, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


def _frame_number(img):
    a = np.asarray(img, dtype=np.float32)
    return int(round(a[8:40, 8:40].mean() / 16)) + 16 * int(round(a[8:40, 72:104].mean() / 16))


MPEG = {"g": "15", "bf": "2", "qmin": "1", "qmax": "2"}


@pytest.mark.skipif(not HAS_AV, reason="PyAV not installed")
@pytest.mark.parametrize("ext,fmt,codec,opts", [
    ("mpg", "mpeg", "mpeg2video", MPEG),       # program stream: timestamps start at ~0.5 s
    ("m2v", "mpeg2video", "mpeg2video", MPEG),  # raw elementary stream: starts one frame in
    ("mkv", "matroska", "ffv1", {}),
])
def test_read_segment_starts_on_the_requested_frame(tmp_path, ext, fmt, codec, opts):
    from nigmo_sr.apps.video_lab.video_io import probe, read_segment
    path = tmp_path / f"numbered.{ext}"
    _write_numbered(path, fmt, codec, opts=opts)
    info = probe(str(path))
    for start in (0, 1, 37, 64, 100):
        frames = read_segment(info, start, 5)
        assert [_frame_number(f) for f in frames] == list(range(start, start + 5)), start
