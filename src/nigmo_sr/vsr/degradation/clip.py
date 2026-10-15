"""``Clip``: a list of PIL frames on which image-style calls apply per frame.

This is what lets every image degradation filter work on video unchanged:

    clip = degrade_chroma(clip, blur_radius=1.5)                 # per frame
    clip = clip.filter(ImageFilter.GaussianBlur(radius=1))       # per frame
    clip = clip.resize((360, 240), Image.BILINEAR)               # per frame
    clip = mpeg2_compress(clip, qscale=12)                       # temporal: whole clip

Temporal filters take and return a whole ``Clip``.
"""
import functools
from typing import Callable, Iterable

from PIL import Image


class Clip(list):
    """Frames of one video clip (PIL images, all the same size)."""

    def __init__(self, frames: Iterable = ()):
        super().__init__(frames)

    @property
    def size(self):
        return self[0].size if self else (0, 0)

    def copy(self) -> "Clip":
        return Clip(f.copy() for f in self)

    def map(self, fn: Callable, *args, **kwargs) -> "Clip":
        return Clip(fn(f, *args, **kwargs) for f in self)

    def filter(self, image_filter) -> "Clip":
        return Clip(f.filter(image_filter) for f in self)

    def resize(self, size, resample=None, *args, **kwargs) -> "Clip":
        if resample is None:
            return Clip(f.resize(size, *args, **kwargs) for f in self)
        return Clip(f.resize(size, resample, *args, **kwargs) for f in self)

    def __getattr__(self, name):
        # Forward other Image methods/attributes (clip.convert("RGB"), clip.mode, ...).
        if name.startswith("_") or not len(self):
            raise AttributeError(name)
        attrs = [getattr(f, name) for f in self]
        if not callable(attrs[0]):
            return attrs[0]

        def per_frame(*args, **kwargs):
            out = [a(*args, **kwargs) for a in attrs]
            return Clip(out) if all(isinstance(o, Image.Image) for o in out) else out

        return per_frame


def as_clip(frames) -> Clip:
    return frames if isinstance(frames, Clip) else Clip(frames)


def per_frame(fn: Callable) -> Callable:
    """Wrap an image filter so it also accepts a Clip (applied to every frame)."""

    @functools.wraps(fn)
    def wrapper(img, *args, **kwargs):
        if isinstance(img, (Clip, list, tuple)):
            return Clip(fn(f, *args, **kwargs) for f in img)
        return fn(img, *args, **kwargs)

    return wrapper
