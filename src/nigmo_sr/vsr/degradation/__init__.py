"""Video (temporal) degradation for HR-only VSR training and the Video Script Lab.

* ``Clip`` / ``per_frame``: image filters work on clips frame by frame.
* ``micro_shimmer``, ``mpeg2_compress``, ``composite_ntsc``, ``add_grain``, ``degrain``: temporal filters.
* ``degrade_clip``: run a random (or named) preset from ``presets/training.py``
  on HR frames -> LR frames. This is what an HR-only VSR dataset will call.
"""
from .clip import Clip, as_clip, per_frame
from .composite import composite_ntsc
from .grain import add_grain, degrain
from .pipeline import TEMPORAL_STEP_HANDLERS, apply_video_step, degrade_clip, run_video_preset
from .presets import load_training_presets, training_presets_path
from .temporal import micro_shimmer, mpeg2_backend, mpeg2_compress

__all__ = ["Clip", "as_clip", "per_frame", "micro_shimmer", "mpeg2_compress", "mpeg2_backend", "composite_ntsc", "add_grain", "degrain",
           "degrade_clip", "run_video_preset", "apply_video_step", "TEMPORAL_STEP_HANDLERS",
           "load_training_presets", "training_presets_path"]
