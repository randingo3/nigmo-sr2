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
    "composite_ntsc": {
        "decoder": H("How the TV separates colour from brightness again: where the artefacts come from.",
                     marks={"1d": "Notch filter (cheap TVs, VCRs): rainbows on any fine detail (stripes, text, "
                                  "fabric) and dots along colour edges.",
                            "2d": "Line comb (most TVs from the late 80s): vertical detail is clean; rainbows "
                                  "on diagonals and hanging dots on horizontal colour edges.",
                            "3d": "Frame comb (high-end): clean while the picture is still, artefacts only "
                                  "where it moves."}),
        "raster": H("Pixel grid the composite signal is sampled on.",
                    marks={"ntsc": "Resample to the 758x480 NTSC raster and back: dots and rainbows sized as on "
                                   "a real SD picture (HD frames get SD-soft too).",
                           "source": "The frame's own pixels (one sample per pixel, pattern repeats every 4 px). "
                                     "No resampling."}),
        "chroma_bandwidth": H("How much colour detail the encoder keeps.",
                              marks={"wide": "U/V at 1.3 MHz (studio / good encoder).",
                                     "narrow": "Q at 0.6 MHz, as in broadcast YIQ: more colour bleed."}),
        "comb_threshold": H("2D comb: how different neighbouring lines may be (IRE) before the comb stops "
                            "using them. Only used by the 2D and 3D decoders.",
                            low="Gives up quickly: chroma left in luma (dots) and lost colour on detail.",
                            high="Combs across unlike lines: vertical colour smear and hanging dots."),
        "chroma_gain": H("Decoder saturation.", pivot=1,
                         low="Washed-out colour (0 = black and white, but dots and rainbows remain in luma).",
                         high="Oversaturated colour; rainbows get louder too.",
                         marks={1: "Normal."}),
        "chroma_phase": H("Decoder hue error (degrees), like a misadjusted tint knob.", pivot=0,
                          low="Hues rotate one way (skin tones towards magenta).",
                          high="Hues rotate the other way (skin tones towards green).",
                          marks={0: "Correct hue."}),
        "frame_phase": H("Which subcarrier phase the clip starts on. The pattern flips every frame "
                         "(that is the crawl); this picks which way round it starts.",
                         marks={0: "Starts on phase A.", 1: "Starts on phase B (the dot pattern inverted)."}),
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
