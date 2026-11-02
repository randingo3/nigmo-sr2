"""Run a user filter script against an image with a restricted namespace.

The script sees ``src_img`` plus Pillow, numpy and the degradation filters, and
must assign ``out_img`` (or define ``process(src_img)``).
"""
import io
import random

from PIL import Image, ImageChops, ImageEnhance, ImageFilter, ImageOps, ImageStat

from ...sisr.degradation.filters import (
    apply_chroma_overshoot,
    apply_chromatic_aberration,
    apply_echo_effect,
    apply_lighten_bloom,
    degrade_chroma,
    directional_emboss,
    directional_halo,
    ghost_layer,
    horizontal_smear,
    jpeg_roundtrip,
    resize_for_degrade,
    vertical_smear,
)

try:
    import numpy as np
except Exception:
    np = None


class ScriptExecutionError(RuntimeError):
    pass


#: Image filters available to scripts by name.
IMAGE_FILTERS = {
    "apply_echo_effect": apply_echo_effect,
    "apply_lighten_bloom": apply_lighten_bloom,
    "degrade_chroma": degrade_chroma,
    "apply_chroma_overshoot": apply_chroma_overshoot,
    "vertical_smear": vertical_smear,
    "horizontal_smear": horizontal_smear,
    "directional_emboss": directional_emboss,
    "directional_halo": directional_halo,
    "apply_chromatic_aberration": apply_chromatic_aberration,
    "ghost_layer": ghost_layer,
    "jpeg_roundtrip": jpeg_roundtrip,
    "resize_for_degrade": resize_for_degrade,
}

_SAFE_BUILTINS = {
    "abs": abs, "min": min, "max": max, "sum": sum, "len": len, "range": range, "enumerate": enumerate,
    "zip": zip, "map": map, "filter": filter, "list": list, "tuple": tuple, "dict": dict, "set": set,
    "float": float, "int": int, "bool": bool, "str": str, "round": round, "sorted": sorted,
    "reversed": reversed, "isinstance": isinstance, "Exception": Exception,
}


def base_namespace() -> dict:
    """Pillow/numpy modules every lab script can use."""
    return {"Image": Image, "ImageFilter": ImageFilter, "ImageOps": ImageOps, "ImageEnhance": ImageEnhance,
            "ImageChops": ImageChops, "ImageStat": ImageStat, "np": np, "io": io, "random": random}


def exec_script(script: str, namespace: dict, filename: str = "<image-script>") -> str:
    """Run ``script`` in ``namespace`` with restricted builtins; returns its print() output.

    print() is captured per call (not by redirecting sys.stdout, which is
    process-wide and would swallow other threads' output during live preview).
    Globals and locals are one namespace, so functions defined in the script
    (e.g. ``process(src_img)``) can see the filters and Pillow modules too.
    """
    captured_io = io.StringIO()

    def script_print(*args, **kwargs):
        kwargs.pop("file", None)
        print(*args, file=captured_io, **kwargs)

    namespace["__builtins__"] = dict(_SAFE_BUILTINS, print=script_print)
    exec(compile(script, filename, "exec"), namespace)
    return captured_io.getvalue()


def run_user_script(src_img, script):
    """Returns ``(out_img, captured_print_output)``."""
    local_ns = dict(base_namespace(), **IMAGE_FILTERS, src_img=src_img.copy(), out_img=None)
    captured = exec_script(script, local_ns)

    out_img = local_ns.get("out_img")
    if out_img is None and callable(local_ns.get("process")):
        out_img = local_ns["process"](src_img.copy())

    if out_img is None:
        raise ScriptExecutionError(
            "Your script did not produce an image. Assign the result to `out_img`, or define process(src_img)."
        )

    if not isinstance(out_img, Image.Image):
        raise ScriptExecutionError("`out_img` must be a Pillow Image.")

    return out_img, captured
