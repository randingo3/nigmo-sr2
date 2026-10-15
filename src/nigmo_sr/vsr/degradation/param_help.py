"""Hover descriptions for the temporal filters' parameters (format: ``sisr/degradation/param_help.py``)."""
from typing import Dict

from ...sisr.degradation.param_help import H, ParamHelp

TEMPORAL_PARAM_HELP: Dict[str, Dict[str, ParamHelp]] = {
    "micro_shimmer": {
        "amplitude": H("How far fine detail is displaced each frame (px).",
                       low="Barely-there crawl (~0.2).",
                       high="Detail visibly wobbles and swims around.",
                       marks={0: "No movement (only the flicker, if any)."}),
        "detail_sigma": H("Which detail shimmers: everything finer than this blur size.",
                          low="Only the finest, pixel-level texture shimmers (aliasing / sharpening crawl).",
                          high="Larger features and whole edges shimmer too."),
        "gain_jitter": H("How much detail contrast flickers between frames.",
                         low="Steady contrast: detail mostly just moves.",
                         high="Detail fades in and out strongly from frame to frame.",
                         marks={0: "No flicker."}),
        "field_scale": H("Size of the regions that wobble together (px).",
                         low="Every few pixels move on their own: fizzing.",
                         high="Large regions move together: gentle warping."),
        "persistence": H("How much each frame's shimmer follows the previous one.",
                         low="Completely new pattern every frame: fast fizz.",
                         high="Slow, smooth drifting."),
        "luma_only": H("Which detail shimmers.",
                       marks={True: "Brightness detail only, as in most real footage.",
                              False: "Colour detail shimmers too."}),
        "seed": H("Random pattern. Every value gives a different, equally random shimmer "
                  "(training uses a fresh one for each clip)."),
    },
    "mpeg2": {
        "qscale": H("Fixed quantizer: how coarsely blocks are coded. Unused when the bitrate cap is above 0.",
                    low="Near transparent (1-4).",
                    high="Blocking, mosquito noise, flat blocky motion; 20+ is very heavy."),
        "gop": H("Frames from one I-frame (full keyframe) to the next.",
                 low="Frequent keyframes: errors don't last.",
                 high="Errors build up and stick until the next keyframe, then the picture 'pulses'.",
                 marks={1: "Every frame is a keyframe: no motion compensation at all."}),
        "bframes": H("B-frames between reference frames (predicted from both sides).",
                     low="Few B-frames.",
                     high="More cheap in-between frames: softer, more temporal smearing.",
                     marks={0: "Only I- and P-frames."}),
        "motion_est": H("How the encoder searches for motion.",
                        marks={"epzs": "Normal, good motion search.",
                               "xone": "A faster, less thorough search.",
                               "zero": "No search: moving areas are predicted from the same place. Ghosting, "
                                       "smearing, stuck grain (strongest with a bitrate cap)."}),
        "bitrate_bpp": H("Bitrate cap in bits per pixel per frame. The main lever for motion artefacts: "
                         "under a cap the encoder can't afford to fix bad predictions.",
                         low="Starved (0.08-0.15): bad motion search shows as ghosting, smearing, stuck grain. "
                             "About 0.08 is the codec's floor.",
                         high="Generous (0.6+): decent DVD-like quality.",
                         marks={0: "Off: the fixed quantizer is used instead."}),
        "me_range": H("Largest motion vector the encoder may use (+-px).",
                      low="Anything moving faster than this per frame is mispredicted: smearing, ghosts.",
                      high="Only very fast motion escapes the search.",
                      marks={0: "Unlimited (normal)."}),
        "mv_penalty": H("Multiplier on the cost of motion vectors.",
                        low="Vectors are cheap: motion is followed accurately.",
                        high="A 'lazy' encoder that prefers no motion: stuck grain, dragged textures.",
                        marks={1: "Normal."}),
        "interlaced": H("Frame or field coding.",
                        marks={False: "Progressive (frame) coding.",
                               True: "Field DCT and field motion estimation, as on broadcast and DVD: "
                                     "artefacts differ between alternate lines on motion."}),
    },
}
