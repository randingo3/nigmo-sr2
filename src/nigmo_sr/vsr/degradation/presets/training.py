"""Video degradation presets for HR-only VSR training.

Same format as the SISR presets: each step has an ``op``, parameters given as
``(lo, hi)`` (sampled uniformly; ints -> randint), ``[choices]`` or fixed
values, and a ``probability``. Values are sampled ONCE per clip, so per-frame
ops (all image ops) are identical on every frame; temporal ops
(``micro_shimmer``, ``mpeg2``) work across the frames of the clip.

Edit freely, or add presets with the Video Script Lab's "Export" button.
"""

PRESETS = {
    "sd_tape_mpeg2": {
        "description": "Soft SD source, mild shimmer, chroma bleed, moderate MPEG-2.",
        "steps": [
            {"op": "gaussian_blur", "radius": (0.3, 1.0), "probability": 0.8},
            {"op": "resize", "scale_factor": [2], "resample": ["bilinear", "bicubic"], "probability": 1.0},
            {"op": "micro_shimmer", "amplitude": (0.15, 0.45), "detail_sigma": (0.8, 1.6), "gain_jitter": (0.04, 0.18), "field_scale": (12.0, 48.0), "persistence": (0.0, 0.5), "luma_only": [True], "probability": 0.6},
            {"op": "chroma", "blur_radius": (1.0, 3.0), "axis": ["h"], "shift": (-1, 1), "probability": 0.7},
            {"op": "mpeg2", "qscale": (6, 16), "gop": (8, 15), "bframes": (0, 2), "motion_est": ["epzs", "epzs", "xone"], "probability": 1.0},
        ],
    },
    "heavy_mpeg2_motion": {
        "description": "Starved MPEG-2 with poor motion search: strong blocking and temporal smearing.",
        "steps": [
            {"op": "resize", "scale_factor": [2], "resample": ["bilinear"], "probability": 1.0},
            {"op": "unsharp_mask", "radius": (1.0, 2.0), "percent": (80, 200), "threshold": (0, 2), "probability": 0.5},
            {"op": "mpeg2", "qscale": (16, 28), "gop": (10, 18), "bframes": (1, 3), "motion_est": ["zero", "epzs"], "probability": 1.0},
        ],
    },
}
