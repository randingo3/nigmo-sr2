"""Temporal degradation filters: they take and return a whole Clip.

* ``micro_shimmer``  fine detail "crawls" from frame to frame while flat areas
  stay stable (sub-pixel jitter + gain flicker of the high-frequency band).
* ``mpeg2_compress`` real MPEG-2 encode -> decode (libavcodec), so it produces
  genuine blocking, mosquito noise, GOP "pulsing" and motion-compensation errors.

Both are deterministic for the same inputs (shimmer: same ``seed``).
"""
import importlib.util
import io
import math
import os
import shutil
import subprocess
from typing import List

import numpy as np
from PIL import Image

from .clip import Clip, as_clip, check_cancelled, map_frames

# --------------------------------------------------------------------------- helpers


def _gauss_kernel(sigma: float) -> np.ndarray:
    r = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return k / k.sum()


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur of an HxW float array (reflect borders)."""
    if sigma <= 0:
        return a.copy()
    k = _gauss_kernel(sigma)
    r = len(k) // 2
    h, w = a.shape
    p = np.pad(a, ((r, r), (0, 0)), mode="reflect")
    out = np.zeros_like(a)
    for i, kv in enumerate(k):
        out += kv * p[i:i + h]
    p = np.pad(out, ((0, 0), (r, r)), mode="reflect")
    out = np.zeros_like(a)
    for i, kv in enumerate(k):
        out += kv * p[:, i:i + w]
    return out


def _upsample(grid: np.ndarray, h: int, w: int) -> np.ndarray:
    return np.asarray(Image.fromarray(grid.astype(np.float32), mode="F").resize((w, h), Image.BICUBIC), dtype=np.float32)


def _warp(a: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Bilinear sample ``a`` at (y + dy, x + dx), clamped at the borders."""
    h, w = a.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    sx = np.clip(xx + dx, 0, w - 1)
    sy = np.clip(yy + dy, 0, h - 1)
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx, fy = sx - x0, sy - y0
    top = a[y0, x0] * (1 - fx) + a[y0, x1] * fx
    bot = a[y1, x0] * (1 - fx) + a[y1, x1] * fx
    return top * (1 - fy) + bot * fy


# --------------------------------------------------------------------------- micro shimmer


def micro_shimmer(
    clip,
    amplitude: float = 0.35,
    detail_sigma: float = 1.2,
    gain_jitter: float = 0.12,
    field_scale: float = 24.0,
    persistence: float = 0.0,
    luma_only: bool = True,
    seed: int = 0,
) -> Clip:
    """Temporal micro shimmer: fine detail jitters/flickers between frames.

    Each frame is split into a base (Gaussian blur, ``detail_sigma``) and a
    detail band. The detail band is re-added displaced by a smooth random
    sub-pixel field (``amplitude`` px, spatial scale ``field_scale`` px) and
    scaled by a random gain (``gain_jitter``), drawn fresh every frame.
    ``persistence`` (0..0.95) correlates successive frames (0 = independent,
    fastest flicker). ``luma_only`` changes brightness detail only, like most
    real shimmer (telecine/scaler aliasing, unstable sharpening).
    """
    clip = as_clip(clip)
    if not len(clip):
        return Clip()
    rng = np.random.default_rng(int(seed))
    w, h = clip.size
    scale = max(2.0, float(field_scale))
    gh, gw = int(math.ceil(h / scale)) + 2, int(math.ceil(w / scale)) + 2
    a = float(np.clip(persistence, 0.0, 0.95))
    b = math.sqrt(1.0 - a * a)
    # The random fields must be drawn in frame order (persistence links each to the previous);
    # the pixel work per frame is independent, so it goes through map_frames (parallel in the lab).
    states, state = [], None
    for _ in clip:
        noise = rng.standard_normal((4, gh, gw)).astype(np.float32)
        g_global = rng.standard_normal(1).astype(np.float32)
        state = (noise, g_global) if state is None else (a * state[0] + b * noise, a * state[1] + b * g_global)
        states.append(state)

    def shimmer_frame(item):
        frame, state = item
        fields = [_upsample(state[0][i], h, w) for i in range(3)]
        dx, dy, gain_field = (f / (f.std() + 1e-6) for f in fields)
        gain = 1.0 + float(gain_jitter) * (0.5 * float(state[1][0]) + 0.85 * gain_field)

        rgb = np.asarray(frame.convert("RGB"), dtype=np.float32)
        if luma_only:
            y = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
            base = _blur(y, detail_sigma)
            new_y = base + gain * _warp(y - base, dx * amplitude, dy * amplitude)
            res = rgb + (new_y - y)[..., None]
        else:
            res = np.empty_like(rgb)
            for c in range(3):
                ch = rgb[..., c]
                base = _blur(ch, detail_sigma)
                res[..., c] = base + gain * _warp(ch - base, dx * amplitude, dy * amplitude)
        return Image.fromarray(np.clip(np.rint(res), 0, 255).astype(np.uint8), mode="RGB")

    return Clip(map_frames(shimmer_frame, zip(clip, states)))


# --------------------------------------------------------------------------- MPEG-2

#: "auto" (PyAV if installed, else the ffmpeg CLI), "pyav" or "ffmpeg".
MPEG2_BACKEND = os.environ.get("NIGMO_MPEG2_BACKEND", "auto")
MPEG2_FPS = 25


#: VBV buffer used by the bitrate cap, in frames' worth of bits (small = harsh, like a starved encoder).
MPEG2_VBV_FRAMES = 6


def _mpeg2_options(qscale, gop, bframes, motion_est, bitrate_bpp=0.0, me_range=0, mv_penalty=1.0,
                   interlaced=False, width=0, height=0):
    """libavcodec mpeg2video options (the same names work for PyAV and the ffmpeg CLI)."""
    opts = {"g": str(max(1, int(gop))), "bf": str(int(np.clip(bframes, 0, 4))), "motion_est": str(motion_est),
            "threads": "1"}
    if bitrate_bpp and bitrate_bpp > 0:
        # Capped bitrate (VBV): the encoder can't afford to fix bad predictions, so motion
        # compensation errors, skipped/coarse P/B blocks and stuck grain show up. The rate is a
        # *pressure*, not an exact target: on hard content (fast motion, poor motion search) the
        # actual rate overshoots, and below ~0.1 bpp it bottoms out at quantizer 31.
        rate = max(16_000, int(float(bitrate_bpp) * width * height * MPEG2_FPS))
        buf = max(int(rate / MPEG2_FPS * MPEG2_VBV_FRAMES), 32_768)
        opts.update({"b": str(rate), "maxrate": str(rate), "minrate": "0", "bufsize": str(buf), "bt": str(rate),
                     "qmin": "2", "qmax": "31"})
    else:
        q = str(int(np.clip(round(qscale), 1, 31)))
        opts.update({"qmin": q, "qmax": q})
    if me_range and int(me_range) > 0:
        opts["me_range"] = str(int(me_range))
    if mv_penalty and float(mv_penalty) != 1.0:
        opts["mepc"] = str(max(1, int(round(256 * float(mv_penalty)))))
    if interlaced:
        opts["flags"] = "+ildct+ilme"
    return opts


def _mpeg2_pyav(frames: List[np.ndarray], opts: dict) -> List[np.ndarray]:
    import av
    # FATAL, not ERROR: a bitrate cap underflows the VBV on purpose and libavcodec logs that as an
    # error on every frame ("rc buffer underflow"). Real failures still raise.
    av.logging.set_level(av.logging.FATAL)
    h, w = frames[0].shape[:2]
    buf = io.BytesIO()
    out = av.open(buf, "w", format="mpeg2video")
    s = out.add_stream("mpeg2video", rate=MPEG2_FPS)
    s.width, s.height, s.pix_fmt = w, h, "yuv420p"
    s.options = opts
    for a in frames:
        check_cancelled()  # a superseded lab preview stops here instead of encoding the whole clip
        for pkt in s.encode(av.VideoFrame.from_ndarray(a, format="rgb24")):
            out.mux(pkt)
    for pkt in s.encode():
        out.mux(pkt)
    out.close()
    inp = av.open(io.BytesIO(buf.getvalue()), "r", format="mpegvideo")  # raw MPEG-1/2 ES demuxer
    try:
        return [f.to_ndarray(format="rgb24") for f in inp.decode(video=0)]
    finally:
        inp.close()


def _mpeg2_ffmpeg(frames: List[np.ndarray], opts: dict) -> List[np.ndarray]:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError("MPEG-2 needs PyAV (pip install av) or ffmpeg on PATH")
    h, w = frames[0].shape[:2]
    args = [exe, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(MPEG2_FPS),
            "-i", "pipe:0", "-c:v", "mpeg2video", "-pix_fmt", "yuv420p"]
    for k, v in opts.items():
        args += [f"-{k}", v]
    args += ["-f", "mpeg2video", "pipe:1"]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    es = subprocess.run(args, input=b"".join(f.tobytes() for f in frames), capture_output=True,
                        check=True, creationflags=flags).stdout
    raw = subprocess.run([exe, "-v", "error", "-f", "mpegvideo", "-i", "pipe:0", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "pipe:1"], input=es, capture_output=True, check=True,
                         creationflags=flags).stdout
    n = len(raw) // (w * h * 3)
    return [np.frombuffer(raw, np.uint8, w * h * 3, i * w * h * 3).reshape(h, w, 3) for i in range(n)]


def mpeg2_backend() -> str:
    if MPEG2_BACKEND in ("pyav", "ffmpeg"):
        return MPEG2_BACKEND
    return "pyav" if importlib.util.find_spec("av") is not None else "ffmpeg"


def mpeg2_compress(
    clip,
    qscale: int = 8,
    gop: int = 12,
    bframes: int = 2,
    motion_est: str = "epzs",
    bitrate_bpp: float = 0.0,
    me_range: int = 0,
    mv_penalty: float = 1.0,
    interlaced: bool = False,
) -> Clip:
    """Real MPEG-2 round trip (4:2:0, I/P/B frames, motion compensation).

    * ``qscale`` 1 (best) .. 31 (worst): fixed quantizer (ignored when ``bitrate_bpp`` > 0).
    * ``gop``: frames between I-frames; ``bframes``: B-frames between references.
    * ``motion_est``: "epzs" (normal), "xone", or "zero" (no motion search).
    * ``bitrate_bpp``: > 0 caps the bitrate (bits per pixel per frame, resolution
      independent; ~0.6 decent, ~0.15 starved, <= 0.08 the codec's floor). This is
      what makes motion-compensation problems visible: at a fixed quantizer the
      encoder simply intra-codes badly predicted blocks, under a cap it can't.
    * ``me_range``: limit motion vectors to +-N pixels (0 = unlimited); motion
      faster than N px/frame is mispredicted.
    * ``mv_penalty``: multiplier on the cost of motion vectors (1 = normal); high
      values make a "lazy" encoder that prefers no motion (more stuck/smeared areas).
    * ``interlaced``: field-based DCT and motion estimation, as in broadcast/DVD.

    Bad motion search (``motion_est="zero"``, small ``me_range``, high ``mv_penalty``)
    costs about 0.5-1 dB at a fixed quantizer but 3-4 dB under a bitrate cap.
    """
    clip = as_clip(clip)
    if not len(clip):
        return Clip()
    arrs = [np.asarray(f.convert("RGB"), dtype=np.uint8) for f in clip]
    h, w = arrs[0].shape[:2]
    ph, pw = h + (h % 2), w + (w % 2)   # yuv420p needs even dimensions
    if (ph, pw) != (h, w):
        arrs = [np.pad(a, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge") for a in arrs]
    opts = _mpeg2_options(qscale, gop, bframes, motion_est, bitrate_bpp, me_range, mv_penalty, interlaced, pw, ph)
    run = _mpeg2_pyav if mpeg2_backend() == "pyav" else _mpeg2_ffmpeg
    dec = run([np.ascontiguousarray(a) for a in arrs], opts)
    if len(dec) != len(arrs):
        raise RuntimeError(f"MPEG-2 round trip returned {len(dec)} frames for {len(arrs)}")
    return Clip(Image.fromarray(np.ascontiguousarray(d[:h, :w])) for d in dec)


from .composite import composite_ntsc  # noqa: E402  (separate module: the NTSC composite round trip)
from .grain import add_grain, degrain  # noqa: E402

TEMPORAL_FILTERS = {"micro_shimmer": micro_shimmer, "mpeg2_compress": mpeg2_compress, "composite_ntsc": composite_ntsc,
                    "add_grain": add_grain, "degrain": degrain}
