"""Preset-driven video degradation (the HR-only VSR training entry point).

``degrade_clip(hr_frames, out_size, seed=...)`` runs one preset from
``presets/training.py`` on a whole clip:

* parameters are sampled ONCE per clip, so per-frame (image) ops are applied
  identically to every frame, as real degradations are;
* image ops reuse the SISR step handlers frame by frame;
* temporal ops (``micro_shimmer``, ``mpeg2``) process the clip as a whole;
* the result is exactly ``out_size`` (like the SISR pipeline).
"""
import random
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image

from ...sisr.degradation.api import seed_context
from ...sisr.degradation.pipeline import DEFAULT_SCALE_FACTOR, STEP_HANDLERS as IMAGE_STEP_HANDLERS
from ...sisr.degradation.pipeline import _sample_step, _should_apply, apply_step as apply_image_step
from .clip import Clip, as_clip
from .composite import composite_ntsc
from .grain import add_grain, degrain
from .temporal import micro_shimmer, mpeg2_compress


def _op(log, text):
    log.setdefault("ops", []).append(text)


def _micro_shimmer(clip, s, log):
    seed = int(s["seed"]) if "seed" in s else random.randrange(2 ** 31)
    kw = {k: s[k] for k in ("amplitude", "detail_sigma", "gain_jitter", "field_scale", "persistence", "luma_only") if k in s}
    _op(log, "micro_shimmer(" + ",".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in kw.items()) + ")")
    return micro_shimmer(clip, seed=seed, **kw)


def _mpeg2(clip, s, log):
    kw = {"qscale": int(round(s.get("qscale", 8))), "gop": int(round(s.get("gop", 12))),
          "bframes": int(round(s.get("bframes", 2))), "motion_est": s.get("motion_est", "epzs"),
          "bitrate_bpp": float(s.get("bitrate_bpp", 0.0)), "me_range": int(round(s.get("me_range", 0))),
          "mv_penalty": float(s.get("mv_penalty", 1.0)), "interlaced": bool(s.get("interlaced", False))}
    log["mpeg2_qscale"] = kw["qscale"]
    rate = f"bpp={kw['bitrate_bpp']:.3g}" if kw["bitrate_bpp"] > 0 else f"q={kw['qscale']}"
    _op(log, f"mpeg2({rate},gop={kw['gop']},bf={kw['bframes']},me={kw['motion_est']},range={kw['me_range']},"
             f"pen={kw['mv_penalty']:.3g},il={int(kw['interlaced'])})")
    return mpeg2_compress(clip, **kw)


def _composite(clip, s, log):
    kw = {k: s[k] for k in ("decoder", "raster", "chroma_bandwidth", "comb_threshold", "chroma_gain",
                            "chroma_phase") if k in s}
    # The starting subcarrier phase is random per clip unless the preset fixes it.
    kw["frame_phase"] = int(s["frame_phase"]) if "frame_phase" in s else random.randrange(2)
    _op(log, "composite(" + ",".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in kw.items()) + ")")
    return composite_ntsc(clip, **kw)


def _kwargs(s, names):
    return {k: s[k] for k in names if k in s}


def _fmt(name, kw):
    return name + "(" + ",".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in kw.items()) + ")"


def _grain(clip, s, log):
    kw = _kwargs(s, ("noise_type", "strength", "size", "response", "chroma", "stuck"))
    _op(log, _fmt("grain", kw))
    seed = int(s["seed"]) if "seed" in s else random.randrange(2 ** 31)
    return add_grain(clip, seed=seed, **kw)


def _degrain(clip, s, log):
    kw = _kwargs(s, ("temporal_radius", "temporal_threshold", "motion_comp", "spatial_threshold",
                     "spatial_radius", "grain_retention", "sharpen"))
    for k in ("temporal_radius", "spatial_radius"):
        if k in kw:
            kw[k] = int(round(kw[k]))
    _op(log, _fmt("degrain", kw))
    return degrain(clip, **kw)


#: op -> (clip, sampled_step, log) -> Clip
TEMPORAL_STEP_HANDLERS: Dict[str, Callable] = {
    "micro_shimmer": _micro_shimmer,
    "mpeg2": _mpeg2,
    "composite": _composite,
    "grain": _grain,
    "degrain": _degrain,
}


def apply_video_step(clip, step: Dict[str, Any], log: Dict[str, Any],
                     out_size: Optional[Tuple[int, int]] = None,
                     scale_factor: float = DEFAULT_SCALE_FACTOR) -> Clip:
    """Apply one already-sampled step to every frame (image op) or the clip (temporal op)."""
    clip = as_clip(clip)
    op = step["op"]
    if op in TEMPORAL_STEP_HANDLERS:
        return as_clip(TEMPORAL_STEP_HANDLERS[op](clip, step, log))
    if op in IMAGE_STEP_HANDLERS:
        frames = []
        for i, frame in enumerate(clip):
            frames.append(apply_image_step(frame, step, log if i == 0 else {}, out_size, scale_factor))
        return Clip(frames)
    raise ValueError(f"Unknown video preset op: {op}")


def choose_preset(preset_name: Optional[str] = None, presets: Optional[dict] = None):
    if presets is None:
        from .presets.training import PRESETS as presets
    if preset_name is None:
        preset_name = random.choice(list(presets.keys()))
    if preset_name not in presets:
        raise KeyError(f"Unknown video preset: {preset_name}")
    return preset_name, presets[preset_name]


def run_video_preset(frames, preset_name: Optional[str] = None, out_size: Optional[Tuple[int, int]] = None,
                     scale_factor: float = DEFAULT_SCALE_FACTOR, presets: Optional[dict] = None):
    """Returns ``(Clip, log)``. With ``out_size`` every frame ends up exactly that size."""
    clip = Clip(f.convert("RGB") for f in frames)
    log: Dict[str, Any] = {}
    name, preset = choose_preset(preset_name, presets)
    log["preset"] = name
    resize_seen = False
    for raw in preset["steps"]:
        if not _should_apply(raw):
            continue
        step = _sample_step(raw)
        is_resize = step["op"] == "resize"
        clip = apply_video_step(clip, step, log, out_size if is_resize else None, scale_factor)
        resize_seen = resize_seen or is_resize
    if out_size is not None and clip.size != tuple(out_size):
        clip = clip.resize(tuple(out_size), Image.Resampling.LANCZOS)
        log["forced_final_resize"] = f"{out_size[0]}x{out_size[1]}"
    elif not resize_seen and out_size is None:
        w, h = clip.size
        clip = clip.resize((max(1, int(w // scale_factor)), max(1, int(h // scale_factor))), Image.Resampling.LANCZOS)
    log["op_order"] = "->".join(log.get("ops", []))
    return clip, log


def degrade_clip(hr_frames, out_size: Tuple[int, int], *, preset_name: Optional[str] = None,
                 seed: Optional[int] = None, presets: Optional[dict] = None) -> List[Image.Image]:
    """HR frames -> degraded LR frames of ``out_size`` (a random preset unless named).

    ``seed`` makes it deterministic (validation); training passes None.
    """
    with seed_context(seed):
        clip, _ = run_video_preset(hr_frames, preset_name=preset_name, out_size=out_size, presets=presets)
    return list(clip)
