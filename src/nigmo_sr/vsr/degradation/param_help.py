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
    "grain": {
        "noise_type": H("Kind of noise. Stack several Add Grain filters to mix kinds.",
                        marks={"gaussian": "White sensor noise, every pixel independent (larger size: coarser, softer).",
                               "film": "Clumpy film grain, two grain sizes mixed.",
                               "blotchy": "Low-frequency mottling: what a weak degrainer leaves behind, or chroma "
                                          "blotches with colour up.",
                               "snow": "Analogue RF snow: noise stretched along the line.",
                               "row": "Every line offset a little: tape / sensor row noise, banding.",
                               "column": "Every column offset: fixed-pattern sensor noise (set stuck to 1).",
                               "impulse": "Salt & pepper dots, or dead / hot pixels with stuck up. Strength sets "
                                          "how many."}),
        "strength": H("Noise level: standard deviation in 8-bit levels where the tone response peaks. For "
                      "impulse: density (4 = 1% of pixels).",
                      low="Subtle; 2-4 is clean digital footage.",
                      high="Heavy; 20+ is very grainy, high-ISO or pushed film.",
                      marks={0: "No noise."}),
        "size": H("Grain size in pixels.",
                  low="Below 1: finer than a pixel, soft and smooth.",
                  high="Coarse grain or big blotches (blotchy uses about 6x this)."),
        "response": H("How the amount depends on brightness.",
                      marks={"flat": "The same everywhere.",
                             "shadows": "Mostly in dark areas (underexposed digital).",
                             "midtones": "Peaks in mid-greys, fades in black and white: film-like.",
                             "highlights": "Mostly in bright areas.",
                             "shot": "Grows with the square root of brightness: photon noise.",
                             "multiplicative": "Proportional to brightness: speckle."}),
        "chroma": H("Colour noise: how much each channel gets its own noise.",
                    low="Monochrome grain: brightness only.",
                    high="Independent R/G/B noise: coloured sensor noise.",
                    marks={0: "Brightness only."}),
        "stuck": H("How much of the pattern stays frozen across frames.",
                   low="Fresh noise every frame (real grain).",
                   high="Frozen: fixed-pattern noise, dead pixels, or grain stuck by compression / degraining.",
                   marks={0: "Fresh every frame.", 1: "Completely frozen."}),
        "seed": H("Random pattern. Every value gives a different, equally random noise "
                  "(training uses a fresh one for each clip)."),
    },
    "degrain": {
        "temporal_radius": H("How many frames on each side are averaged with the current one.",
                             low="Fewer frames: less temporal cleaning, fewer ghosts.",
                             high="More frames: cleaner still areas, longer ghost trails on motion.",
                             marks={0: "No temporal stage (spatial only)."}),
        "temporal_threshold": H("How different (8-bit levels) a neighbouring frame's pixel may be and still be "
                                "averaged in.",
                                low="Only near-identical pixels: moving and very grainy areas stay noisy.",
                                high="Averages across motion: ghost trails and smeared moving detail "
                                     "(255 = blind frame averaging).",
                                marks={0: "Temporal averaging off."}),
        "motion_comp": H("Whether neighbouring frames are aligned before averaging.",
                         marks={"none": "No alignment: motion turns into ghosting unless the threshold is low.",
                                "block": "16 px block matching (MVTools-style), searching +-8 px per frame: moving "
                                         "things line up, but wrong vectors and faster motion leave blocky, smudged "
                                         "edges."}),
        "spatial_threshold": H("Edge-preserving smoothing: local contrast (8-bit levels) below this gets "
                               "flattened.",
                               low="Gentle: fine grain softened, texture kept.",
                               high="Waxy, plastic look: skin, fabric and foliage texture wiped out.",
                               marks={0: "No spatial smoothing."}),
        "spatial_radius": H("Size of the smoothing window (px).",
                            low="Small: removes only fine grain, leaves low-frequency blotches.",
                            high="Large: removes blotches too, flatter and more smeared.",
                            marks={0: "No spatial smoothing."}),
        "grain_retention": H("Adds back part of the noise that was removed (the 'keep some grain' slider).",
                             low="Nothing added back.",
                             high="Most of the original grain back, over a smoothed base."),
        "sharpen": H("Unsharp mask after degraining, as is often done.",
                     low="None or mild.",
                     high="Halos and sharpened leftover noise.",
                     marks={0: "No sharpening."}),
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
