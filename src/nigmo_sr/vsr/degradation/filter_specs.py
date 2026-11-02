"""Filters available to video degradation: every image filter (applied per frame)
plus temporal filters that see the whole clip.

``VIDEO_FILTER_SPECS`` drives the Video Script Lab (Add Filter menu, controls);
``EXPORT_OPS`` maps each lab filter to a training-preset step ``op`` so a lab
chain can be exported to ``presets/training.py``.
"""
from typing import Dict, List, Tuple

from ...sisr.degradation.filter_specs import FILTER_SPECS, C, F, FilterSpec, I, attach_help
from .grain import NOISE_TYPES, RESPONSES
from .param_help import TEMPORAL_PARAM_HELP

TEMPORAL_SPECS: List[FilterSpec] = [
    FilterSpec("micro_shimmer", "Micro Shimmer", "Temporal", "call", "micro_shimmer",
               (F("amplitude", 0.35, 0, 2, 0.01, label="amplitude (px)"),
                F("detail_sigma", 1.2, 0.3, 5, 0.05, label="detail size"),
                F("gain_jitter", 0.12, 0, 0.6, 0.01, label="detail flicker"),
                F("field_scale", 24.0, 2, 128, 1, label="wobble scale (px)"),
                F("persistence", 0.0, 0, 0.95, 0.01, label="persistence"),
                C("luma_only", True, (True, False), label="luma only"),
                I("seed", 0, 0, 9999, label="seed")),
               doc="Fine detail jitters and flickers between frames while flat areas stay stable."),
    FilterSpec("mpeg2", "MPEG-2 Compression", "Temporal", "call", "mpeg2_compress",
               (I("qscale", 8, 1, 31, label="quantizer (1-31)"),
                I("gop", 12, 1, 60, label="GOP length"),
                I("bframes", 2, 0, 4, label="B-frames"),
                C("motion_est", "epzs", ("epzs", "xone", "zero"), label="motion search"),
                F("bitrate_bpp", 0.0, 0, 1, 0.01, label="bitrate cap (bpp)"),
                I("me_range", 0, 0, 64, label="search range (px)"),
                F("mv_penalty", 1.0, 1, 32, 0.5, label="vector penalty"),
                C("interlaced", False, (False, True), label="interlaced")),
               doc="Real MPEG-2 encode/decode: blocking, mosquito noise, GOP pulsing, motion-compensation "
                   "errors. A bitrate cap (> 0 bpp; quantizer then unused) is what makes bad motion search "
                   "(zero / small range / high vector penalty) visible."),
    FilterSpec("composite_ntsc", "Composite Video (NTSC)", "Temporal", "call", "composite_ntsc",
               (C("decoder", "2d", ("1d", "2d", "3d"), label="decoder"),
                C("raster", "ntsc", ("ntsc", "source"), label="raster"),
                C("chroma_bandwidth", "wide", ("wide", "narrow"), label="chroma bandwidth"),
                F("comb_threshold", 45.0, 2, 100, 1, label="comb threshold (IRE)"),
                F("chroma_gain", 1.0, 0, 3, 0.05, label="chroma gain"),
                F("chroma_phase", 0.0, -45, 45, 1, label="hue error (deg)"),
                C("frame_phase", 0, (0, 1), label="frame phase")),
               doc="NTSC composite encode/decode (after ld-decode-tools): dot crawl, rainbowing and "
                   "hanging dots from separating chroma and luma again."),
    FilterSpec("grain", "Add Grain / Noise", "Noise / Grain", "call", "add_grain",
               (C("noise_type", "film", NOISE_TYPES, label="noise type"),
                F("strength", 8.0, 0, 60, 0.5, label="strength"),
                F("size", 1.0, 0.25, 8, 0.05, label="grain size (px)"),
                C("response", "midtones", RESPONSES, label="tone response"),
                F("chroma", 0.3, 0, 1, 0.01, label="colour"),
                F("stuck", 0.0, 0, 1, 0.01, label="stuck (frozen)"),
                I("seed", 0, 0, 9999, label="seed")),
               doc="Many kinds of grain and noise; stack several to mix them."),
    FilterSpec("degrain", "Degrain (spatio-temporal)", "Noise / Grain", "call", "degrain",
               (I("temporal_radius", 1, 0, 3, label="temporal radius (frames)"),
                F("temporal_threshold", 12.0, 0, 255, 0.5, label="temporal threshold"),
                C("motion_comp", "none", ("none", "block"), label="motion compensation"),
                F("spatial_threshold", 6.0, 0, 40, 0.5, label="spatial threshold"),
                I("spatial_radius", 2, 0, 8, label="spatial radius (px)"),
                F("grain_retention", 0.0, 0, 1, 0.01, label="grain retention"),
                F("sharpen", 0.0, 0, 3, 0.05, label="sharpen after")),
               doc="Imperfect degraining: ghost trails, waxy smoothing, blotchy leftovers, blocky "
                   "motion-compensation smears, sharpened residue."),
]

TEMPORAL_SPECS = attach_help(TEMPORAL_SPECS, TEMPORAL_PARAM_HELP)

VIDEO_FILTER_SPECS: List[FilterSpec] = list(FILTER_SPECS) + TEMPORAL_SPECS
VIDEO_SPECS_BY_KEY: Dict[str, FilterSpec] = {s.key: s for s in VIDEO_FILTER_SPECS}
VIDEO_GROUPS: List[str] = list(dict.fromkeys(s.group for s in VIDEO_FILTER_SPECS))


def video_specs_in_group(group: str) -> List[FilterSpec]:
    return [s for s in VIDEO_FILTER_SPECS if s.group == group]


# --------------------------------------------------------------------------- export to training presets
# spec key -> (step op, {lab param: step key}); params not listed are passed through by name.
EXPORT_OPS: Dict[str, Tuple[str, Dict[str, str]]] = {
    "gaussian_blur": ("gaussian_blur", {}),
    "box_blur": ("box_blur", {}),
    "unsharp_mask": ("unsharp_mask", {}),
    "median": ("median", {}),
    "vertical_smear": ("vertical_smear", {}),
    "horizontal_smear": ("horizontal_smear", {}),
    "chroma": ("chroma", {}),
    "chroma_overshoot": ("chroma_overshoot", {}),
    "chromatic_aberration": ("chromatic_aberration", {}),
    "echo": ("echo", {}),
    "lighten_bloom": ("lighten_bloom", {}),
    "emboss": ("emboss", {}),
    "halo": ("directional_halo", {}),
    "ghost_layer": ("ghost_layer", {}),
    "jpeg": ("jpeg", {}),
    "resize": ("resize", {}),                  # width/height -> size, see export_step
    "resize_for_degrade": ("resize", {}),
    "micro_shimmer": ("micro_shimmer", {}),
    "mpeg2": ("mpeg2", {}),
    "composite_ntsc": ("composite", {}),
    "grain": ("grain", {}),
    "degrain": ("degrain", {}),
}
#: Never exported as fixed values: training draws a fresh one per clip.
NOT_EXPORTED = {"seed"}


def export_step(spec: FilterSpec, params: Dict[str, object]) -> dict:
    """One lab filter -> one training step with fixed values (edit ranges later)."""
    op, renames = EXPORT_OPS[spec.key]
    step = {"op": op}
    if spec.key == "resize":
        # A list means "choose one" in presets, so an exact size is a one-option choice.
        step["size"] = [(int(params["width"]), int(params["height"]))]
        step["resample"] = [params["resample"]]
    else:
        for p in spec.params:
            if p.name in NOT_EXPORTED:
                continue
            value = params[p.name]
            key = renames.get(p.name, p.name)
            if p.kind == "choice":
                step[key] = [value]
            else:
                step[key] = (value, value)
    step["probability"] = 1.0
    return step
