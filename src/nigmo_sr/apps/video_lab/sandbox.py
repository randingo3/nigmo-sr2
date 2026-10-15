"""Run a video lab script: ``src_clip`` in, ``out_clip`` out.

Image filters are wrapped to apply per frame; temporal filters get the clip.
"""
from PIL import Image

from ...vsr.degradation.clip import Clip, per_frame
from ...vsr.degradation.temporal import TEMPORAL_FILTERS
from ..degrade_lab.sandbox import IMAGE_FILTERS, ScriptExecutionError, base_namespace, exec_script

VIDEO_FILTERS = {**{name: per_frame(fn) for name, fn in IMAGE_FILTERS.items()}, **TEMPORAL_FILTERS}


def run_video_script(src_frames, script: str):
    """Returns ``(Clip, captured_print_output)``."""
    src = Clip(f.copy() for f in src_frames)
    ns = dict(base_namespace(), **VIDEO_FILTERS, Clip=Clip, src_clip=src, out_clip=None)
    captured = exec_script(script, ns, "<video-script>")
    out = ns.get("out_clip")
    if out is None and callable(ns.get("process")):
        out = ns["process"](Clip(f.copy() for f in src_frames))
    if out is None:
        raise ScriptExecutionError("Your script did not produce a clip. Assign the result to `out_clip`.")
    if isinstance(out, Image.Image):
        raise ScriptExecutionError("`out_clip` is a single image; video filters must return a clip.")
    out = Clip(out)
    if not out or not all(isinstance(f, Image.Image) for f in out):
        raise ScriptExecutionError("`out_clip` must be a non-empty list of Pillow images.")
    return out, captured


def run_video_step(clip, expr: str) -> Clip:
    """One filter expression on a clip (used by the incremental preview cache)."""
    out, _ = run_video_script(clip, f"clip = src_clip\nclip = {expr}\nout_clip = clip\n")
    return out
