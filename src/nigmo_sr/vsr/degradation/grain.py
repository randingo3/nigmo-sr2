"""Grain / noise in many flavours, and a deliberately imperfect spatio-temporal degrainer.

``add_grain``: one noise type per call (stack calls to mix them):

* ``gaussian``  white sensor noise (``size`` > 1 makes it coarser / softer).
* ``film``      clumpy two-octave film grain.
* ``blotchy``   low-frequency mottling (what a weak degrainer leaves behind, chroma blotches).
* ``snow``      analogue RF noise, stretched along the line.
* ``row``       per-line offsets (tape / sensor row noise, banding).
* ``column``    per-column offsets (fixed-pattern sensor noise; usually with ``stuck`` = 1).
* ``impulse``   salt & pepper / dead and hot pixels (``strength`` sets the density).

``response`` makes the amount depend on brightness the way real noise does (film grain
peaks in the midtones, photon noise grows with the square root of the signal, speckle
is multiplicative). ``chroma`` mixes in independent per-channel noise (0 = monochrome
grain, 1 = full RGB sensor noise). ``stuck`` blends in a pattern frozen across the clip
(0 = fresh every frame, 1 = fixed pattern / stuck grain).

``degrain``: how degraining goes wrong in practice:

* temporal averaging over +-``temporal_radius`` frames, weighted by how alike the pixels
  are (``temporal_threshold``): set it high and moving things leave ghost trails;
* optional block-matching motion compensation (``motion_comp="block"``, 16 px blocks, as
  MVTools-style degrainers do): wrong vectors smudge edges into blocky smears;
* edge-preserving spatial smoothing (a guided filter, ``spatial_threshold`` /
  ``spatial_radius``): too strong is waxy, plastic skin; a small radius removes only fine
  grain and leaves low-frequency blotches;
* ``grain_retention`` adds back part of what was removed, ``sharpen`` is the usual
  sharpening pass afterwards (halos, sharpened leftover noise).
"""
from typing import List

import numpy as np
from PIL import Image

from .clip import Clip, as_clip, map_frames

NOISE_TYPES = ("gaussian", "film", "blotchy", "snow", "row", "column", "impulse")
RESPONSES = ("flat", "shadows", "midtones", "highlights", "shot", "multiplicative")
_LUMA = np.array([0.299, 0.587, 0.114], np.float32)
_STATIC_STREAM = 1 << 30            # rng stream id of the frozen ("stuck") pattern


# --------------------------------------------------------------------------- noise fields
def _resize(a: np.ndarray, w: int, h: int, resample) -> np.ndarray:
    if a.shape == (h, w):
        return a
    return np.asarray(Image.fromarray(a.astype(np.float32), mode="F").resize((w, h), resample), dtype=np.float32)


def _unit(a: np.ndarray) -> np.ndarray:
    a = a - a.mean()
    return a / (a.std() + 1e-6)


def _scaled_noise(rng, h: int, w: int, sy: float, sx: float) -> np.ndarray:
    """Unit-variance noise with features about ``sy`` x ``sx`` px."""
    gh, gw = max(1, int(round(h / sy))), max(1, int(round(w / sx)))
    n = rng.standard_normal((gh, gw), dtype=np.float32)
    resample = Image.Resampling.BOX if (gh > h or gw > w) else Image.Resampling.BICUBIC
    return _unit(_resize(n, w, h, resample))


def _field(rng, kind: str, h: int, w: int, size: float) -> np.ndarray:
    """One unit-variance HxW noise field of the given type."""
    size = max(0.25, float(size))
    if kind == "film":
        n = 0.75 * _scaled_noise(rng, h, w, size, size) + 0.45 * _scaled_noise(rng, h, w, size * 0.6, size * 0.6)
        n = _unit(n)
        return _unit(np.sign(n) * np.abs(n) ** 1.25)          # a little clumpier than Gaussian
    if kind == "blotchy":
        return _scaled_noise(rng, h, w, size * 6, size * 6)
    if kind == "snow":
        return _scaled_noise(rng, h, w, size, size * 4)
    if kind == "row":
        rows = rng.standard_normal((max(1, int(round(h / size))), 1), dtype=np.float32)
        return _unit(np.broadcast_to(_resize(rows, 1, h, Image.Resampling.NEAREST), (h, w)).copy())
    if kind == "column":
        cols = rng.standard_normal((1, max(1, int(round(w / size)))), dtype=np.float32)
        return _unit(np.broadcast_to(_resize(cols, w, 1, Image.Resampling.NEAREST), (h, w)).copy())
    return _scaled_noise(rng, h, w, size, size)                # gaussian


def _rgb_field(rng, kind, h, w, size, chroma) -> np.ndarray:
    """[H, W, 3]: shared (luma) noise plus ``chroma`` of independent per-channel noise."""
    c = float(np.clip(chroma, 0.0, 1.0))
    mono = _field(rng, kind, h, w, size)
    if c <= 0:
        return np.repeat(mono[..., None], 3, axis=2)
    per = np.stack([_field(rng, kind, h, w, size) for _ in range(3)], axis=2)
    return np.sqrt(1 - c * c) * mono[..., None] + c * per


def _response(y: np.ndarray, kind: str) -> np.ndarray:
    """Noise amount for brightness ``y`` (0..1), 1 at its peak."""
    if kind == "shadows":
        return (1 - y) ** 1.5
    if kind == "midtones":
        return 4 * y * (1 - y)
    if kind == "highlights":
        return y ** 1.5
    if kind == "shot":
        return np.sqrt(np.maximum(y, 0))
    if kind == "multiplicative":
        return y
    return np.ones_like(y)


def add_grain(
    clip,
    noise_type: str = "film",
    strength: float = 8.0,
    size: float = 1.0,
    response: str = "midtones",
    chroma: float = 0.3,
    stuck: float = 0.0,
    seed: int = 0,
) -> Clip:
    """Add one type of noise to every frame (see the module docstring for the types).

    ``strength``: noise standard deviation in 8-bit levels where the response peaks (for
    ``impulse``: density, 4 = 1% of pixels). ``size``: grain size in pixels.
    """
    clip = as_clip(clip)
    if not len(clip):
        return Clip()
    w, h = clip.size
    kind, seed, stuck = str(noise_type), int(seed), float(np.clip(stuck, 0.0, 1.0))
    static_rng = np.random.default_rng([seed, _STATIC_STREAM])
    if kind == "impulse":
        static = (static_rng.random((h, w), dtype=np.float32), static_rng.random((h, w, 5), dtype=np.float32))
    else:
        static = _rgb_field(static_rng, kind, h, w, size, chroma) if stuck > 0 else None

    def grain_frame(item):
        i, frame = item
        rng = np.random.default_rng([seed, i])    # per-frame stream: same result serial or parallel
        a = np.asarray(frame.convert("RGB"), dtype=np.float32)
        if kind == "impulse":
            return Image.fromarray(_impulse(a, rng, static, strength, size, chroma, stuck), mode="RGB")
        n = _rgb_field(rng, kind, h, w, size, chroma) if stuck < 1 else 0.0
        if static is not None:
            n = np.sqrt(stuck) * static + np.sqrt(1 - stuck) * n
        amount = float(strength) * _response(a @ _LUMA / 255.0, str(response))
        return Image.fromarray(np.clip(np.rint(a + n * amount[..., None]), 0, 255).astype(np.uint8), mode="RGB")

    return Clip(map_frames(grain_frame, list(enumerate(clip))))


def _impulse(a, rng, static, strength, size, chroma, stuck):
    """Salt & pepper: ``strength`` / 400 of the pixels (in ``size`` px dots) go to 0 or 255."""
    h, w = a.shape[:2]
    density = float(np.clip(strength / 400.0, 0.0, 0.5))
    size = max(1.0, float(size))
    gh, gw = max(1, int(round(h / size))), max(1, int(round(w / size)))

    def grid(u):
        return _resize(u, w, h, Image.Resampling.NEAREST) if (gh, gw) != (h, w) else u

    # per dot: [white-or-black, use-colour, r, g, b] decisions
    fresh_u, fresh_v = rng.random((gh, gw), dtype=np.float32), rng.random((gh, gw, 5), dtype=np.float32)
    stat_u, stat_v = static[0][:gh, :gw], static[1][:gh, :gw]
    hit = grid((fresh_u < density * (1 - stuck)).astype(np.float32)) > 0.5      # fresh this frame
    stuck_hit = grid((stat_u < density * stuck).astype(np.float32)) > 0.5      # dead / hot pixels
    out = a.copy()
    for mask, v in ((hit, fresh_v), (stuck_hit, stat_v)):
        if not mask.any():
            continue
        mono = (v[..., 0] > 0.5)[..., None].repeat(3, axis=2)                  # white or black
        colour = v[..., 2:] > 0.5                                                # random colour
        pick = np.where((v[..., 1] < float(chroma))[..., None], colour, mono)
        pick = np.stack([grid(pick[..., c].astype(np.float32)) > 0.5 for c in range(3)], axis=2)
        out[mask] = np.where(pick[mask], 255.0, 0.0)
    return out.astype(np.uint8)


# --------------------------------------------------------------------------- degrain
def _box(a: np.ndarray, r: int) -> np.ndarray:
    """Mean over a (2r+1)^2 window on the first two axes (edges repeated)."""
    if r <= 0:
        return a
    n, k = 2 * r + 1, np.float32(1 / (2 * r + 1))
    extra = [(0, 0)] * (a.ndim - 2)
    c = np.cumsum(np.pad(a, [(r + 1, r), (0, 0)] + extra, mode="edge"), axis=0, dtype=np.float32)
    a = (c[n:] - c[:-n]) * k
    c = np.cumsum(np.pad(a, [(0, 0), (r + 1, r)] + extra, mode="edge"), axis=1, dtype=np.float32)
    return (c[:, n:] - c[:, :-n]) * k


def _guided(img: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Self-guided filter per channel: smooths where local variance is below ``eps``."""
    mean = _box(img, r)
    var = np.maximum(_box(img * img, r) - mean * mean, 0)
    a = var / (var + np.float32(eps))
    b = mean - a * mean
    return _box(a, r) * img + _box(b, r)


def _half(a: np.ndarray) -> np.ndarray:
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    a = a[:h, :w]
    return (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) * np.float32(0.25)


def _compensate(cur_l: np.ndarray, ref_l: np.ndarray, ref: np.ndarray, block: int = 16, search: int = 8):
    """Block-matching motion compensation of ``ref`` towards ``cur`` (integer vectors, 16 px
    blocks, +-``search`` px, searched at half resolution with a small bias towards zero motion)."""
    h, w = cur_l.shape
    cs, rs = _half(cur_l), _half(ref_l)
    bs, sr = block // 2, search // 2
    hb, wb = -(-cs.shape[0] // bs), -(-cs.shape[1] // bs)
    pad_c = np.pad(cs, ((0, hb * bs - cs.shape[0]), (0, wb * bs - cs.shape[1])), mode="edge")
    pad_r = np.pad(rs, ((sr, sr + hb * bs - rs.shape[0]), (sr, sr + wb * bs - rs.shape[1])), mode="edge")
    offsets = [(dy, dx) for dy in range(-sr, sr + 1) for dx in range(-sr, sr + 1)]
    costs = np.empty((len(offsets), hb, wb), np.float32)
    for k, (dy, dx) in enumerate(offsets):
        diff = np.abs(pad_c - pad_r[sr + dy:sr + dy + hb * bs, sr + dx:sr + dx + wb * bs])
        costs[k] = diff.reshape(hb, bs, wb, bs).sum(axis=(1, 3)) + 0.004 * bs * bs * (abs(dy) + abs(dx))
    best = costs.argmin(axis=0)
    out = np.empty_like(ref)
    pad_ref = np.pad(ref, ((search, search), (search, search), (0, 0)), mode="edge")
    for k in np.unique(best):
        dy, dx = 2 * offsets[k][0], 2 * offsets[k][1]
        mask = np.kron(best == k, np.ones((block, block), bool))[:h, :w]
        if mask.shape != (h, w):  # odd sizes: the half-res grid is one pixel short
            mask = np.pad(mask, ((0, h - mask.shape[0]), (0, w - mask.shape[1])), mode="edge")
        shifted = pad_ref[search + dy:search + dy + h, search + dx:search + dx + w]
        out[mask] = shifted[mask]
    return out


def degrain(
    clip,
    temporal_radius: int = 1,
    temporal_threshold: float = 12.0,
    motion_comp: str = "none",
    spatial_threshold: float = 6.0,
    spatial_radius: int = 2,
    grain_retention: float = 0.0,
    sharpen: float = 0.0,
) -> Clip:
    """Spatio-temporal denoise with realistic failure modes (see the module docstring).

    ``temporal_threshold`` / ``spatial_threshold`` are in 8-bit levels.
    """
    clip = as_clip(clip)
    if not len(clip):
        return Clip()
    frames: List[np.ndarray] = map_frames(lambda f: np.asarray(f.convert("RGB"), np.float32) * np.float32(1 / 255),
                                          clip)
    lumas = [f @ _LUMA for f in frames]
    radius, n = max(0, int(temporal_radius)), len(frames)
    t_thr = float(temporal_threshold) / 255.0
    eps = (float(spatial_threshold) / 255.0) ** 2
    blocks = str(motion_comp) == "block"

    def degrain_frame(i):
        cur, cur_l = frames[i], lumas[i]
        out = cur
        if radius > 0 and t_thr > 0:
            acc, wsum = cur.copy(), np.ones(cur_l.shape, np.float32)
            for j in range(max(0, i - radius), min(n, i + radius + 1)):
                if j == i:
                    continue
                ref = _compensate(cur_l, lumas[j], frames[j]) if blocks else frames[j]
                d = _box(np.abs(cur_l - ref @ _LUMA), 1)
                # Long-tailed weight (as temporal smoothers use): a pixel at the threshold still counts
                # half, so even high-contrast motion leaves a trail when the threshold is high.
                wgt = np.float32(1) / (np.float32(1) + (d / np.float32(t_thr)) ** 2)
                acc += ref * wgt[..., None]
                wsum += wgt
            out = acc / wsum[..., None]
        if eps > 0 and int(spatial_radius) > 0:
            out = _guided(out, int(spatial_radius), eps)
        if grain_retention:
            out = out + np.float32(grain_retention) * (cur - out)
        if sharpen:
            out = out + np.float32(sharpen) * (out - _box(out, 1))
        return Image.fromarray(np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8), mode="RGB")

    return Clip(map_frames(degrain_frame, range(n)))
