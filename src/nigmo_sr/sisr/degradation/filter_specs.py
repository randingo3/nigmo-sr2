"""UI / script metadata for every degradation filter usable in Image Script Lab.

Each ``FilterSpec`` says how the filter is written in a lab script and what
controls its parameters get (slider range + step, or a list of choices).

Two call styles exist:

* ``kind="call"``    ``img = degrade_chroma(img, blur_radius=1.5, axis='h')``
                     (functions in ``filters.py``)
* ``kind="pil"``     ``img = img.filter(ImageFilter.GaussianBlur(radius=2))``
* ``kind="resize"``  ``img = img.resize((720, 540), Image.BILINEAR)``

To make a new filter available in the lab: write it in ``filters.py`` and add
one ``FilterSpec`` below. ``tests/test_lab_chain.py`` checks that every spec
matches its function's signature.
"""
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

from .param_help import IMAGE_PARAM_HELP, ParamHelp


@dataclass(frozen=True)
class ParamSpec:
    name: str
    default: object
    kind: str = "float"          # "float" | "int" | "choice"
    min: float = 0.0
    max: float = 1.0
    step: float = 0.01
    choices: Tuple = ()
    label: Optional[str] = None
    help: Optional[ParamHelp] = None   # hover text in the labs (see param_help.py)

    @property
    def title(self) -> str:
        return self.label or self.name.replace("_", " ")


@dataclass(frozen=True)
class FilterSpec:
    key: str                     # stable id
    label: str                   # menu / block title
    group: str                   # menu group
    kind: str                    # "call" | "pil" | "resize"
    func: str                    # function name (call), ImageFilter class (pil), or "resize"
    params: Tuple[ParamSpec, ...] = field(default_factory=tuple)
    doc: str = ""

    def param(self, name: str) -> ParamSpec:
        for p in self.params:
            if p.name == name:
                return p
        raise KeyError(name)

    def defaults(self) -> Dict[str, object]:
        return {p.name: p.default for p in self.params}


def F(name, default, lo, hi, step=0.01, label=None):
    return ParamSpec(name, default, "float", lo, hi, step, label=label)


def I(name, default, lo, hi, step=1, label=None):
    return ParamSpec(name, default, "int", lo, hi, step, label=label)


def C(name, default, choices: Sequence, label=None):
    return ParamSpec(name, default, "choice", choices=tuple(choices), label=label)


RESAMPLE_CHOICES = ("nearest", "box", "bilinear", "hamming", "bicubic", "lanczos")

FILTER_SPECS: List[FilterSpec] = [
    # ---- blur / sharpen (Pillow) -------------------------------------------------
    FilterSpec("gaussian_blur", "Gaussian Blur", "Blur / Sharpen", "pil", "GaussianBlur",
               (F("radius", 2.0, 0, 20, 0.05),)),
    FilterSpec("box_blur", "Box Blur", "Blur / Sharpen", "pil", "BoxBlur",
               (F("radius", 1.0, 0, 20, 0.05),)),
    FilterSpec("unsharp_mask", "Unsharp Mask", "Blur / Sharpen", "pil", "UnsharpMask",
               (F("radius", 2.0, 0, 10, 0.05), I("percent", 150, 0, 1000), I("threshold", 3, 0, 255))),
    FilterSpec("median", "Median Filter", "Blur / Sharpen", "pil", "MedianFilter",
               (C("size", 3, (3, 5, 7, 9)),)),
    FilterSpec("vertical_smear", "Vertical Smear", "Blur / Sharpen", "call", "vertical_smear",
               (F("radius", 2, 0, 10, 1),)),
    FilterSpec("horizontal_smear", "Horizontal Smear", "Blur / Sharpen", "call", "horizontal_smear",
               (F("radius", 2, 0, 10, 1),)),
    # ---- chroma ----------------------------------------------------------------------
    FilterSpec("chroma", "Chroma Blur + Shift", "Chroma", "call", "degrade_chroma",
               (F("blur_radius", 1.5, 0, 15, 0.05), C("axis", "h", ("h", "v")), F("shift", 2, -10, 10, 1))),
    FilterSpec("chroma_overshoot", "Chroma Overshoot", "Chroma", "call", "apply_chroma_overshoot",
               (F("edge_threshold", 24, 0, 255, 1), F("edge_radius", 2.0, 0, 10, 0.05),
                F("saturation_boost", 1.8, 0, 10, 0.05))),
    FilterSpec("chromatic_aberration", "Chromatic Aberration", "Chroma", "call", "apply_chromatic_aberration",
               (C("channel", "r", ("r", "g", "b")), C("axis", "x", ("x", "y", "z", "sx", "sy")),
                F("strength", 1.0, -10, 10, 0.05), F("compensation_ratio", 1.0 / 3.0, 0, 1, 0.01))),
    # ---- edges / ringing -----------------------------------------------------------
    FilterSpec("echo", "Echo / Ringing", "Edges / Ringing", "call", "apply_echo_effect",
               (F("echo_radius", 5, 0, 40, 0.5), F("echo_opacity", 1.2, 0, 2, 0.01),
                F("darken_opacity", 0.35, 0, 1, 0.01))),
    FilterSpec("lighten_bloom", "Lighten / Darken Bloom", "Edges / Ringing", "call", "apply_lighten_bloom",
               (F("blur_radius", 1.9, 0, 10, 0.05), F("strength", 1.1, -20, 5, 0.05))),
    FilterSpec("emboss", "Directional Emboss", "Edges / Ringing", "call", "directional_emboss",
               (C("direction", "left", ("left", "right")), F("strength", 0.75, 0, 3, 0.05))),
    FilterSpec("halo", "Directional Halo", "Edges / Ringing", "call", "directional_halo",
               (C("direction", "left", ("left", "right")), F("blur_radius", 1.8, 0, 10, 0.05),
                F("shift", 2.0, 0, 10, 0.1), F("strength", 0.5, 0, 2, 0.01), F("clip_value", 24.0, 0, 255, 1),
                F("darken", 1.0, 0, 3, 0.05), F("brighten", 1.0, 0, 3, 0.05))),
    FilterSpec("ghost_layer", "Ghost Layer", "Edges / Ringing", "call", "ghost_layer",
               (F("x_shift", 4, -20, 20, 0.05, label="x shift (px)"), F("y_shift", 0, -20, 20, 0.05, label="y shift (px)"),
                F("opacity", 0.35, 0, 1, 0.01), C("blend_mode", "normal", ("normal", "darken", "lighten"), label="blend")),
               doc="Overlays a shifted copy of the image: ghosting / glow like the one to the right on dbox."),
    # ---- compression ---------------------------------------------------------------
    FilterSpec("jpeg", "JPEG Round-trip", "Compression", "call", "jpeg_roundtrip",
               (I("quality", 65, 1, 100),)),
    # ---- resize --------------------------------------------------------------------
    FilterSpec("resize", "Resize (exact size)", "Resize", "resize", "resize",
               (I("width", 720, 1, 4096), I("height", 540, 1, 4096), C("resample", "bilinear", RESAMPLE_CHOICES))),
    FilterSpec("resize_for_degrade", "Resize (by factor)", "Resize", "call", "resize_for_degrade",
               (F("scale_factor", 2, 1, 8, 0.25), C("resample", "lanczos", RESAMPLE_CHOICES))),
]



def attach_help(specs: Sequence[FilterSpec], table: Dict[str, Dict[str, ParamHelp]]) -> List[FilterSpec]:
    """Copies of ``specs`` whose params carry their ``ParamHelp`` from ``table``."""
    out = []
    for spec in specs:
        helps = table.get(spec.key, {})
        params = tuple(replace(p, help=helps[p.name]) if p.name in helps else p for p in spec.params)
        out.append(replace(spec, params=params))
    return out


FILTER_SPECS = attach_help(FILTER_SPECS, IMAGE_PARAM_HELP)

SPECS_BY_KEY: Dict[str, FilterSpec] = {s.key: s for s in FILTER_SPECS}
CALL_SPECS: Dict[str, FilterSpec] = {s.func: s for s in FILTER_SPECS if s.kind == "call"}
PIL_SPECS: Dict[str, FilterSpec] = {s.func: s for s in FILTER_SPECS if s.kind == "pil"}
GROUPS: List[str] = list(dict.fromkeys(s.group for s in FILTER_SPECS))


def specs_in_group(group: str) -> List[FilterSpec]:
    return [s for s in FILTER_SPECS if s.group == group]
