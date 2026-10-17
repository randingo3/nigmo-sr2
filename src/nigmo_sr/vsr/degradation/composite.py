"""NTSC composite video round trip: dot crawl, rainbowing (cross-colour), hanging dots.

A numpy port of the signal path in ld-decode-tools (github.com/simoninns/ld-decode-tools):
``ld-chroma-encoder`` (RGB -> composite) and ``ld-chroma-decoder``'s NTSC comb filter
(``comb.cpp``: ``split1D`` / ``split2D`` / ``splitIQ`` / ``filterIQ`` / ``adjustY``).

The signal is sampled at 4x the colour subcarrier (fSC = 3.579545 MHz), so one
subcarrier cycle is 4 samples and a 4:3 active line is 758 samples. Chroma (U/V,
low-passed to 1.3 MHz) is quadrature-modulated on top of luma. The subcarrier has
227.5 cycles per line, so its phase flips on every line of a field and on every frame:

    phase(sample k, frame line y, frame f) = 90 deg * k + 180 deg * ((f + y % 2 + y // 2) % 2)

(odd frame lines are the second field, 263 lines later). The decoder has to separate
chroma from luma again, and that's where the artefacts come from:

* ``1d``  band-pass "notch" decoder (cheap TVs, ``ntsc1d``): any fine luma detail near
  3.58 MHz is decoded as colour -> rainbows on stripes, text, fabric; chroma left in
  luma -> dots along colour edges.
* ``2d``  adaptive 3-line comb (``ntsc2d``): subtracts lines of the same field, whose
  chroma is in opposite phase. Detail that repeats vertically separates cleanly; it
  fails on diagonals (rainbows) and on horizontal colour edges (hanging dots).
* ``3d``  frame comb (like ``ntsc3d``): uses the previous/next frame where the picture
  is static, falls back to 2D where it moves, so artefacts appear only on motion.

The residue flips sign every frame (the frame phase flips), which is what makes the
dots crawl and the rainbows shimmer.
"""
from functools import lru_cache
from typing import List

import numpy as np
from PIL import Image

from .clip import Clip, as_clip, map_frames

ACTIVE_W, ACTIVE_H = 758, 480      # 4fSC samples per active line, active lines per frame

# 1.3 MHz chroma low-pass (ld-chroma-encoder uvFilter) and 0.6 MHz narrowband-Q filter (qFilter)
_UV_LP = np.array([0.0021, 0.0191, 0.0903, 0.2308, 0.3153, 0.2308, 0.0903, 0.0191, 0.0021])
_Q_LP = np.array([0.0002, 0.0027, 0.0085, 0.0171, 0.0278, 0.0398, 0.0522, 0.0639, 0.0742, 0.0821, 0.0872, 0.0889,
                  0.0872, 0.0821, 0.0742, 0.0639, 0.0522, 0.0398, 0.0278, 0.0171, 0.0085, 0.0027, 0.0002])
# Decoder I/Q low-pass after demodulation (ld-decode deemp.h c_colorlp_b), normalised to unity gain
_IQ_LP = np.array([2.236562025869846e-03, 9.679572273064329e-03, 6.100849475810623e-03, -2.082153208645807e-02,
                   -4.872917723725065e-02, -1.535300561979003e-02, 1.137084573789944e-01, 2.775133160099456e-01,
                   3.533666167131518e-01, 2.775133160099456e-01, 1.137084573789944e-01, -1.535300561979003e-02,
                   -4.872917723725065e-02, -2.082153208645807e-02, 6.100849475810623e-03, 9.679572273064329e-03,
                   2.236562025869846e-03])
_IQ_LP = _IQ_LP / _IQ_LP.sum()
#: 3D comb: frame-to-frame difference (signal units, 0.08 = 8 IRE) at which a pixel counts as moving.
MOTION_THRESHOLD = 0.08
_SIN33, _COS33 = np.float32(np.sin(np.radians(33.0))), np.float32(np.cos(np.radians(33.0)))
_RGB_TO_YUV = np.array([[0.299, 0.587, 0.114],
                        [-0.147141, -0.288869, 0.436010],
                        [0.614975, -0.514965, -0.100010]], np.float32)
_YUV_TO_RGB = np.array([[1.0, 0.0, 1.139883],
                        [1.0, -0.394642, -0.580622],
                        [1.0, 2.032062, 0.0]], np.float32)


def _fir(a: np.ndarray, taps: np.ndarray) -> np.ndarray:
    """Symmetric FIR along the last axis (edges repeated); mirrored taps are summed in pairs."""
    n, w = len(taps) // 2, a.shape[-1]
    p = np.pad(a, [(0, 0)] * (a.ndim - 1) + [(n, n)], mode="edge")
    out = p[..., n:n + w] * np.float32(taps[n])
    tmp = np.empty_like(out)
    for i in range(n):
        np.add(p[..., i:i + w], p[..., 2 * n - i:2 * n - i + w], out=tmp)
        tmp *= np.float32(taps[i])
        out += tmp
    return out


@lru_cache(maxsize=16)
def _carrier(parity: int, h: int, w: int):
    """sin/cos of the subcarrier at every sample of a frame of this parity (read-only, cached)."""
    y = np.arange(h)
    flip = np.where((parity + y % 2 + y // 2) % 2 == 1, -1.0, 1.0)[:, None]
    k = np.arange(w) % 4
    s = (np.array([0.0, 1.0, 0.0, -1.0])[k][None, :] * flip).astype(np.float32)   # sin(90k + 180 flip)
    c = (np.array([1.0, 0.0, -1.0, 0.0])[k][None, :] * flip).astype(np.float32)
    s.flags.writeable = c.flags.writeable = False
    return s, c


def _encode(rgb: np.ndarray, f: int, narrowband: bool) -> np.ndarray:
    """[3, H, W] R'G'B' 0..1 -> composite [H, W] (0 = black, 1 = white), as ld-chroma-encoder."""
    Y, U, V = np.tensordot(_RGB_TO_YUV, rgb, axes=1)
    if narrowband:  # Y'IQ with Q limited to 0.6 MHz (--chroma-mode narrowband-q)
        I, Q = -_SIN33 * U + _COS33 * V, _COS33 * U + _SIN33 * V
        I, Q = _fir(I, _UV_LP), _fir(Q, _Q_LP)
        U, V = -_SIN33 * I + _COS33 * Q, _COS33 * I + _SIN33 * Q
    else:
        U, V = _fir(np.stack([U, V]), _UV_LP)
    s, c = _carrier(f % 2, *Y.shape)
    return Y + U * s + V * c


def _split1d(x: np.ndarray) -> np.ndarray:
    """Band-pass centred on fSC: [-0.25, 0, 0.5, 0, -0.25] (comb.cpp split1D)."""
    p = np.pad(x, ((0, 0), (2, 2)), mode="edge")
    return (x - (p[:, :-4] + p[:, 4:]) * np.float32(0.5)) * np.float32(0.5)


def _split2d(c1: np.ndarray, k_range: float) -> np.ndarray:
    """Adaptive 3-line comb over same-field lines y-2 / y+2 (comb.cpp split2D)."""
    f32 = np.float32
    zero = np.zeros((2, c1.shape[1]), c1.dtype)
    prev, nxt = np.concatenate([zero, c1[:-2]]), np.concatenate([c1[2:], zero])

    def left(v):  # v[h - 1]
        return np.concatenate([v[:, :1], v[:, :-1]], axis=1)

    A, Ap, An = np.abs(c1), np.abs(prev), np.abs(nxt)
    A1, Ap1, An1 = left(A), left(Ap), left(An)
    # Difference of absolute values: small when the lines are in phase (luma) or opposite (chroma).
    kp = np.abs(A - Ap) + np.abs(A1 - Ap1) - (A + Ap1) * f32(0.10)
    kn = np.abs(A - An) + np.abs(A1 - An1) - (A + An1) * f32(0.10)
    kp = np.clip(f32(1) - kp * f32(1 / k_range), 0, 1)
    kn = np.clip(f32(1) - kn * f32(1 / k_range), 0, 1)
    good = (kn > 0) | (kp > 0)
    kp_one = np.where(kn > 3 * kp, f32(0), kp)      # one neighbour much better: use only that one
    kn_one = np.where(kp > 3 * kn, f32(0), kn)
    sc = np.maximum(f32(2) / np.maximum(kn_one + kp_one, f32(1e-9)), f32(1))
    similar = (np.abs(Ap - An) - np.abs((nxt + prev) * f32(0.2))) <= 0   # neighbours alike: use both
    both = np.where(similar, f32(1), f32(0))
    kp = np.where(good, kp_one * sc, both)
    kn = np.where(good, kn_one * sc, both)
    return ((c1 - prev) * kp + (c1 - nxt) * kn) * f32(0.25)


def _box3(a: np.ndarray) -> np.ndarray:
    p = np.pad(a, 1, mode="edge")
    rows = p[:-2] + p[1:-1] + p[2:]
    return (rows[:, :-2] + rows[:, 1:-1] + rows[:, 2:]) * np.float32(1 / 9)


def _decode(x, f, decoder, k_range, motion_ire, prev_x, next_x, chroma_gain, chroma_phase):
    h, w = x.shape
    c = _split1d(x)
    if decoder in ("2d", "3d"):
        c = _split2d(c, k_range)
    if decoder == "3d" and prev_x is not None and next_x is not None:
        # Frames f-1 and f+1 have the same subcarrier phase, so where the picture is static they
        # are identical and (2x - prev - next) / 4 is pure chroma. Elsewhere fall back to 2D.
        c3 = (x * np.float32(2) - prev_x - next_x) * np.float32(0.25)
        motion = _box3(np.abs(prev_x - next_x))
        still = np.clip(1 - motion / motion_ire, 0, 1)
        c = still * c3 + (1 - still) * c
    # Synchronous demodulation (multiply by twice the carrier, low-pass as in filterIQ), as an
    # analogue TV does. ld-decode's splitIQ instead holds each U/V sample for one extra sample,
    # a half-sample delay that leaves a crawling residue on every colour edge even when the comb
    # is perfect; that's a quirk of its implementation, not of composite video.
    s, co = _carrier(f % 2, h, w)
    c2 = c * np.float32(2)
    U, V = _fir(np.stack([c2 * s, c2 * co]), _IQ_LP)
    # Luma = composite minus the re-modulated chroma (adjustY): whatever chroma the comb missed
    # stays in luma as dots; luma detail the comb took for chroma is lost from luma.
    Y = x - (U * s + V * co)
    if chroma_phase:
        t = np.radians(chroma_phase)
        U, V = U * np.float32(np.cos(t)) - V * np.float32(np.sin(t)), U * np.float32(np.sin(t)) + V * np.float32(np.cos(t))
    g = np.float32(chroma_gain)
    return np.tensordot(_YUV_TO_RGB, np.stack([Y, U * g, V * g]), axes=1)


def _to_planes(img: Image.Image, w: int, h: int) -> np.ndarray:
    img = img.convert("RGB")
    if img.size != (w, h):
        img = img.resize((w, h), Image.Resampling.BICUBIC)
    return np.asarray(img, dtype=np.float32).transpose(2, 0, 1) * np.float32(1 / 255)


def _from_planes(rgb: np.ndarray, size) -> Image.Image:
    out = Image.fromarray(np.clip(np.rint(rgb.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8), mode="RGB")
    return out if out.size == tuple(size) else out.resize(size, Image.Resampling.BICUBIC)


def composite_ntsc(
    clip,
    decoder: str = "2d",
    raster: str = "ntsc",
    chroma_bandwidth: str = "wide",
    comb_threshold: float = 45.0,
    chroma_gain: float = 1.0,
    chroma_phase: float = 0.0,
    frame_phase: int = 0,
) -> Clip:
    """NTSC composite encode + decode of a clip (same size out).

    * ``decoder``: "1d" (notch: rainbows everywhere), "2d" (line comb: dots on horizontal
      colour edges, rainbows on diagonals), "3d" (frame comb: clean when still, artefacts
      on motion).
    * ``raster``: "ntsc" resamples each frame to the 758x480 NTSC raster and back (dots
      sized as on a real SD picture); "source" uses the frame's own pixel grid (one
      sample per pixel: the subcarrier repeats every 4 px, no resampling).
    * ``chroma_bandwidth``: "wide" (U/V at 1.3 MHz) or "narrow" (Q at 0.6 MHz, more bleed).
    * ``comb_threshold``: how different (IRE) neighbouring lines may be before the 2D comb
      stops using them; lower = gives up sooner (more dots / rainbow), higher = combs across
      unlike lines (vertical chroma smear, hanging dots).
    * ``chroma_gain`` / ``chroma_phase``: decoder saturation and hue error (degrees).
    * ``frame_phase``: which subcarrier phase the clip starts on (0/1: shifts the crawl).
    """
    clip = as_clip(clip)
    if not len(clip):
        return Clip()
    size = clip.size
    w, h = (ACTIVE_W, ACTIVE_H) if raster == "ntsc" else size
    narrow = chroma_bandwidth == "narrow"
    k_range = max(float(comb_threshold), 0.5) / 100.0          # IRE -> signal units (100 IRE = 1.0)
    base = int(frame_phase)
    comps: List[np.ndarray] = map_frames(lambda item: _encode(_to_planes(item[1], w, h), base + item[0], narrow),
                                         list(enumerate(clip)))

    def decode(i):
        prev_x = comps[i - 1] if i > 0 else None
        next_x = comps[i + 1] if i + 1 < len(comps) else None
        rgb = _decode(comps[i], base + i, str(decoder), k_range, MOTION_THRESHOLD, prev_x, next_x,
                      float(chroma_gain), float(chroma_phase))
        return _from_planes(rgb, size)

    return Clip(map_frames(decode, range(len(comps))))
