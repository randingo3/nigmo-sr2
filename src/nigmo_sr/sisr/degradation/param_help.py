"""Hover descriptions for every filter parameter in the Script Labs.

Each ``ParamHelp`` says what a parameter does (``text``) and what the low and
high ends of its slider look like (``low`` / ``high``). The lab highlights the
end the current value is on: below ``pivot`` is the low side (default: the
middle of the slider range). ``marks`` describe exact values that mean
something special (``0`` = off) and, for dropdowns, each option.

``tests/test_param_help.py`` checks that every parameter has one.
"""
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class ParamHelp:
    text: str
    low: str = ""
    high: str = ""
    pivot: Optional[float] = None
    marks: Tuple[Tuple[object, str], ...] = ()

    def mark(self, value) -> Optional[str]:
        """The note for exactly ``value`` (a special slider value or a dropdown option), if any."""
        for v, note in self.marks:
            if _same(v, value):
                return note
        return None


def _same(a, b) -> bool:
    if isinstance(a, (bool, str)) or isinstance(b, (bool, str)):
        return str(a) == str(b)  # True must not match 1
    try:
        return abs(float(a) - float(b)) < 1e-9
    except (TypeError, ValueError):
        return False


def H(text, low="", high="", pivot=None, marks=()):
    return ParamHelp(text, low, high, pivot, tuple(marks.items()) if isinstance(marks, dict) else tuple(marks))


_RESAMPLE = {
    "nearest": "Picks the closest pixel: blocky, jagged, aliased edges.",
    "box": "Averages the covered pixels: soft, with some aliasing.",
    "bilinear": "Soft and slightly blurry; little ringing.",
    "hamming": "Like bilinear, a little sharper when downscaling.",
    "bicubic": "Sharper, with slight ringing next to edges.",
    "lanczos": "Sharpest, with the most ringing / halo next to edges.",
}

IMAGE_PARAM_HELP: Dict[str, Dict[str, ParamHelp]] = {
    "gaussian_blur": {
        "radius": H("Blur strength (Gaussian sigma, px).",
                    low="Little or no blur; ~0.5-1 is a slight softening, like a soft lens or mild scaling.",
                    high="Heavy blur: fine detail and edges wash out completely.",
                    marks={0.0: "No blur."}),
    },
    "box_blur": {
        "radius": H("Averages a square of +-radius px around each pixel.",
                    low="Subtle softening with a slightly boxy feel.",
                    high="Strong flat smear; boxy streaks along edges.",
                    marks={0.0: "No blur."}),
    },
    "unsharp_mask": {
        "radius": H("Width of the halo the sharpening builds around edges (px).",
                    low="Thin, crisp sharpening of fine detail.",
                    high="Wide bright/dark halos around edges: the oversharpened-TV look."),
        "percent": H("How strongly edges are boosted.",
                     low="Mild sharpening; ~50-150 still looks natural.",
                     high="Extreme: harsh ringing halos, noise and grain blown up.",
                     marks={0: "No sharpening."}),
        "threshold": H("Minimum edge contrast that gets sharpened (0-255).",
                       low="Everything is sharpened, including noise and grain.",
                       high="Only strong edges are sharpened; flat areas and texture are left alone.",
                       marks={255: "Nothing is sharpened."}),
    },
    "median": {
        "size": H("Window of the median filter: removes speckle and flattens texture.",
                  marks={3: "Light: removes single-pixel noise, rounds tiny details.",
                         5: "Moderate: painterly, fine texture gone.",
                         7: "Strong: blotchy, oil-painting look.",
                         9: "Very strong: large flat patches, thin lines disappear."}),
    },
    "vertical_smear": {
        "radius": H("Averages each pixel with +-radius rows above and below.",
                    low="Slight vertical softness, like field blending or line doubling.",
                    high="Strong vertical streaking; horizontal lines and text smear out.",
                    marks={0: "No change."}),
    },
    "horizontal_smear": {
        "radius": H("Averages each pixel with +-radius columns left and right.",
                    low="Slight horizontal softness, like a low-bandwidth video signal.",
                    high="Strong horizontal streaking; vertical lines smear out.",
                    marks={0: "No change."}),
    },
    "chroma": {
        "blur_radius": H("Blurs only the colour (Cb/Cr); brightness stays sharp.",
                         low="Colour stays close to the edges.",
                         high="Colour bleeds well past edges, like VHS / composite video.",
                         marks={0.0: "Colour stays sharp."}),
        "axis": H("Direction of the colour shift.",
                  marks={"h": "Sideways, as on tape and composite video.",
                         "v": "Up/down, as with line or field chroma errors."}),
        "shift": H("Moves colour relative to brightness (px).", pivot=0,
                   low="Colour moved left (h) / up (v); further = wider colour fringe.",
                   high="Colour moved right (h) / down (v); further = wider colour fringe.",
                   marks={0: "No shift."}),
    },
    "chroma_overshoot": {
        "edge_threshold": H("How strong a brightness edge must be to get the saturation boost (0-255).",
                            low="Almost every edge and texture is boosted: colour noise everywhere.",
                            high="Only the hardest edges are boosted.",
                            marks={255: "Nothing is boosted."}),
        "edge_radius": H("Feathering of the edge mask (px).",
                         low="Only the edge pixels themselves: thin, crisp colour fringes.",
                         high="Wide soft bands of oversaturated colour around edges."),
        "saturation_boost": H("Saturation multiplier along edges.", pivot=1,
                              low="Below 1: edges lose colour (0 = grey fringes).",
                              high="Above 1: neon colour fringes along edges.",
                              marks={1: "No change."}),
    },
    "chromatic_aberration": {
        "channel": H("Which colour channel is misaligned.",
                     marks={"r": "Red fringe on one side of edges, cyan on the other.",
                            "g": "Green / magenta fringes.",
                            "b": "Blue / yellow fringes."}),
        "axis": H("How the channel is misaligned.",
                  marks={"x": "Shifted horizontally (strength = px).",
                         "y": "Shifted vertically (strength = px).",
                         "z": "Scaled from the centre: fringes grow towards the corners, like a real lens. "
                              "Keep strength small (0.002-0.02).",
                         "sx": "Scaled horizontally only (keep strength small).",
                         "sy": "Scaled vertically only (keep strength small)."}),
        "strength": H("Shift in px (x / y) or scale change (z / sx / sy: 0.01 = 1%).", pivot=0,
                      low="Negative: shifted the other way / channel shrunk; further = wider fringes.",
                      high="Positive: shifted / channel enlarged; further = wider fringes.",
                      marks={0: "No change."}),
        "compensation_ratio": H("x / y only: moves the whole image back by this fraction of the shift, "
                                "so the fringes sit around the original position.",
                                low="Other channels stay put; the chosen channel carries all the offset.",
                                high="The chosen channel ends up in place and the other channels move instead.",
                                marks={0.0: "No compensation."}),
    },
    "echo": {
        "echo_radius": H("Distance of the ghost copies (px); a fainter pair sits at twice the distance.",
                         low="Thin ringing right next to edges.",
                         high="Separate ghost images, like multipath reception or tape echo."),
        "echo_opacity": H("Strength of the ghost copies.",
                          low="Faint ghosts.",
                          high="Strong, clearly visible ghosts.",
                          marks={0.0: "No echo."}),
        "darken_opacity": H("How much ghosts are limited to darkening the image.",
                            low="Ghosts both lighten and darken.",
                            high="Ghosts only darken: bright echoes are suppressed."),
    },
    "lighten_bloom": {
        "blur_radius": H("Size of the glow (px).",
                         low="Tight glow hugging bright edges.",
                         high="Wide, soft bloom around highlights."),
        "strength": H("Amount of the lighten-only glow.", pivot=0,
                      low="Negative: dark halos beside bright edges (undershoot); -20 is extreme.",
                      high="Positive: bright glow spills from highlights into dark surroundings.",
                      marks={0: "No change."}),
    },
    "emboss": {
        "direction": H("Which way the relief faces.",
                       marks={"left": "Relief edges face left; the image is nudged left by 2 px per strength.",
                              "right": "Mirrored: relief faces right, image nudged right."}),
        "strength": H("Relief depth (also the sideways nudge: 2 px per unit).",
                      low="Faint relief on edges.",
                      high="Strong carved / embossed look on every edge.",
                      marks={0.0: "No change."}),
    },
    "halo": {
        "direction": H("Which side of edges the halo falls on.",
                       marks={"left": "Halo shifted to one side of edges.",
                              "right": "Mirrored: halo on the other side."}),
        "blur_radius": H("Softness of the halo (px).",
                         low="Sharp, ghost-like double edge.",
                         high="Broad, soft halo."),
        "shift": H("Offset of the halo from the edge (px).",
                   low="Halo hugs the edge, like plain sharpening.",
                   high="Halo detached from the edge, like a ghost or pre-echo."),
        "strength": H("Overall halo strength.",
                      low="Faint halos.",
                      high="Heavy halos.",
                      marks={0.0: "No halo."}),
        "clip_value": H("Caps how much any pixel can change (0-255).",
                        low="Subtle halos, even on strong edges.",
                        high="Strong edges get full-contrast halos."),
        "darken": H("Weight of the dark side of the halo.",
                    low="Little or no dark outline.",
                    high="Deep dark outlines.",
                    marks={0.0: "No dark halo."}),
        "brighten": H("Weight of the bright side of the halo.",
                      low="Little or no bright outline.",
                      high="Bright white outlines.",
                      marks={0.0: "No bright halo."}),
    },
    "ghost_layer": {
        "x_shift": H("Horizontal offset of the ghost copy (px; fractions allowed).", pivot=0,
                     low="Negative: ghost to the left; further = wider gap.",
                     high="Positive: ghost to the right; further = wider gap (dbox glow: about 3.5).",
                     marks={0: "No horizontal offset."}),
        "y_shift": H("Vertical offset of the ghost copy (px; fractions allowed).", pivot=0,
                     low="Negative: ghost above; further = wider gap (dvd1: about -2.4).",
                     high="Positive: ghost below; further = wider gap.",
                     marks={0: "No vertical offset."}),
        "opacity": H("How strongly the ghost is mixed in.",
                     low="Faint ghost.",
                     high="Strong ghost; 1 replaces the image with the blend.",
                     marks={0: "No ghost."}),
        "blend_mode": H("How the ghost combines with the image.",
                        marks={"normal": "Plain overlay: a see-through double image.",
                               "darken": "Only darkens: dark shadows trail the edges.",
                               "lighten": "Only lightens: a glow trails bright edges."}),
    },
    "jpeg": {
        "quality": H("JPEG quality (with 4:2:0 colour subsampling).",
                     low="Heavy 8x8 blocking, colour smearing and ringing (1-20 is very harsh).",
                     high="Near lossless; only slight colour softness."),
    },
    "resize": {
        "width": H("Output width (px).",
                   low="Smaller output: more detail lost.",
                   high="Larger than the source: upscaled (softer, no new detail)."),
        "height": H("Output height (px).",
                    low="Smaller output: more detail lost.",
                    high="Larger than the source: upscaled (softer, no new detail)."),
        "resample": H("Resampling filter.", marks=_RESAMPLE),
    },
    "resize_for_degrade": {
        "scale_factor": H("Downscale factor (rounded to a whole number).",
                          low="2 = half size.",
                          high="8 = an eighth of the size: extreme detail loss.",
                          marks={1: "No change.", 1.0: "No change."}),
        "resample": H("Resampling filter.", marks=_RESAMPLE),
    },
}
