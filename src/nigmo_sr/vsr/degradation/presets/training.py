"""Video degradation presets for HR-only VSR training.

Same format as the SISR presets: each step has an ``op``, parameters given as
``(lo, hi)`` (sampled uniformly; ints -> randint), ``[choices]`` or fixed
values, and a ``probability``. Values are sampled ONCE per clip, so per-frame
ops (all image ops) are identical on every frame; temporal ops
(``micro_shimmer``, ``mpeg2``) work across the frames of the clip.

``grain`` / ``degrain``: noise of many kinds, then imperfect degraining.

``composite``: NTSC composite round trip (dot crawl, rainbowing); ``decoder`` 1d/2d/3d.

``mpeg2``: with ``bitrate_bpp`` > 0 the bitrate is capped and ``qscale`` is
unused; the cap is what makes bad motion search (``motion_est: zero``, small
``me_range``, high ``mv_penalty``) show up as ghosting/smearing/stuck grain.

Edit freely, or add presets with the Video Script Lab's "Export" button.
"""

PRESETS = {
    "sd_tape_mpeg2": {
        "description": "Soft SD source, mild shimmer, chroma bleed, moderate fixed-quantizer MPEG-2.",
        "steps": [
            {"op": "gaussian_blur", "radius": (0.3, 1.0), "probability": 0.8},
            {"op": "resize", "scale_factor": [2], "resample": ["bilinear", "bicubic"], "probability": 1.0},
            {"op": "micro_shimmer", "amplitude": (0.15, 0.45), "detail_sigma": (0.8, 1.6), "gain_jitter": (0.04, 0.18), "field_scale": (12.0, 48.0), "persistence": (0.0, 0.5), "luma_only": [True], "probability": 0.6},
            {"op": "chroma", "blur_radius": (1.0, 3.0), "axis": ["h"], "shift": (-1, 1), "probability": 0.7},
            {"op": "mpeg2", "qscale": (6, 16), "gop": (8, 15), "bframes": (0, 2), "motion_est": ["epzs", "epzs", "xone"], "interlaced": [False, False, True], "probability": 1.0},
        ],
    },
    "heavy_mpeg2_motion": {
        "description": "Bitrate-starved MPEG-2 with poor motion search: blocking, ghost trails, smeared motion.",
        "steps": [
            {"op": "resize", "scale_factor": [2], "resample": ["bilinear"], "probability": 1.0},
            {"op": "unsharp_mask", "radius": (1.0, 2.0), "percent": (80, 200), "threshold": (0, 2), "probability": 0.5},
            {"op": "mpeg2", "bitrate_bpp": (0.08, 0.2), "gop": (12, 30), "bframes": (0, 2), "motion_est": ["zero", "epzs"], "me_range": [0, 8, 4], "mv_penalty": (1.0, 8.0), "probability": 1.0},
        ],
    },
    "ntsc_composite_tv": {
        "description": "SD picture through NTSC composite: dot crawl, rainbowing and hanging dots, then mild MPEG-2.",
        "steps": [
            {"op": "resize", "scale_factor": [2], "resample": ["bicubic", "lanczos"], "probability": 1.0},
            {"op": "unsharp_mask", "radius": (0.8, 1.5), "percent": (40, 140), "threshold": (0, 2), "probability": 0.5},
            {"op": "composite", "decoder": ["1d", "2d", "2d", "3d"], "raster": ["source"], "chroma_bandwidth": ["wide", "narrow"],
             "comb_threshold": (20.0, 70.0), "chroma_gain": (0.85, 1.25), "chroma_phase": (-8.0, 8.0), "probability": 1.0},
            {"op": "mpeg2", "bitrate_bpp": (0.3, 0.6), "gop": (12, 15), "bframes": [2], "motion_est": ["epzs"], "probability": 0.6},
        ],
    },
    "grain_imperfect_degrain": {
        "description": "Grainy source cleaned by an imperfect degrainer: waxy texture, blotchy leftovers, ghost trails or blocky MC smears, sometimes resharpened; then MPEG-2.",
        "steps": [
            {"op": "resize", "scale_factor": [2], "resample": ["bicubic", "lanczos"], "probability": 1.0},
            {"op": "grain", "noise_type": ["film", "film", "gaussian"], "strength": (5.0, 18.0), "size": (0.7, 1.8),
             "response": ["midtones", "flat", "shot"], "chroma": (0.0, 0.5), "stuck": (0.0, 0.2), "probability": 1.0},
            {"op": "grain", "noise_type": ["blotchy"], "strength": (1.5, 5.0), "size": (1.0, 3.0), "response": ["flat"],
             "chroma": (0.3, 1.0), "stuck": (0.0, 0.5), "probability": 0.35},
            {"op": "degrain", "temporal_radius": [1, 1, 2], "temporal_threshold": (6.0, 40.0), "motion_comp": ["none", "block"],
             "spatial_threshold": (2.0, 14.0), "spatial_radius": [1, 2, 3], "grain_retention": (0.0, 0.35),
             "sharpen": (0.0, 0.8), "probability": 1.0},
            {"op": "mpeg2", "bitrate_bpp": (0.25, 0.6), "gop": (12, 15), "bframes": [2], "motion_est": ["epzs"], "probability": 0.5},
        ],
    },
    "dvd_interlaced_mild": {
        "description": "DVD-like: interlaced coding at a moderate bitrate cap, normal motion search.",
        "steps": [
            {"op": "resize", "scale_factor": [2], "resample": ["bicubic", "lanczos"], "probability": 1.0},
            {"op": "chroma", "blur_radius": (0.5, 1.5), "axis": ["h"], "shift": (0, 0), "probability": 0.5},
            {"op": "mpeg2", "bitrate_bpp": (0.3, 0.6), "gop": (12, 15), "bframes": [2], "motion_est": ["epzs"], "interlaced": [True], "probability": 1.0},
        ],
    },
}
