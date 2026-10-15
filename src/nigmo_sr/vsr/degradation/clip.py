"""``Clip``: a list of PIL frames on which image-style calls apply per frame.

This is what lets every image degradation filter work on video unchanged:

    clip = degrade_chroma(clip, blur_radius=1.5)                 # per frame
    clip = clip.filter(ImageFilter.GaussianBlur(radius=1))       # per frame
    clip = clip.resize((360, 240), Image.BILINEAR)               # per frame
    clip = mpeg2_compress(clip, qscale=12)                       # temporal: whole clip

Temporal filters take and return a whole ``Clip``.

Per-frame work goes through ``map_frames``: serial by default (training runs one
clip per DataLoader worker), spread over a thread pool inside ``frame_executor``
(the Video Script Lab preview), where it can also be cancelled between frames.
"""
import functools
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Iterable, List, Optional

from PIL import Image


class RenderCancelled(Exception):
    """Raised between frames when ``frame_executor``'s ``cancelled()`` turns true."""


_FRAME_RUNNER: ContextVar = ContextVar("nigmo_frame_runner", default=(None, None))


@contextmanager
def frame_executor(executor=None, cancelled: Optional[Callable[[], bool]] = None):
    """Run per-frame work in this block on ``executor`` (a ``concurrent.futures`` pool) and
    raise ``RenderCancelled`` before any frame once ``cancelled()`` is true. Results are
    identical to the serial path: frames are independent and come back in order."""
    token = _FRAME_RUNNER.set((executor, cancelled))
    try:
        yield
    finally:
        _FRAME_RUNNER.reset(token)


def check_cancelled():
    """For temporal filters' own loops: raise ``RenderCancelled`` if the render was superseded."""
    cancelled = _FRAME_RUNNER.get()[1]
    if cancelled is not None and cancelled():
        raise RenderCancelled()


def map_frames(fn: Callable, items) -> List:
    """``[fn(x) for x in items]``, on the ``frame_executor`` pool if one is active."""
    executor, cancelled = _FRAME_RUNNER.get()

    def run(x):
        if cancelled is not None and cancelled():
            raise RenderCancelled()
        return fn(x)

    items = list(items)
    if executor is None or len(items) < 2:
        return [run(x) for x in items]
    return list(executor.map(run, items))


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
        return Clip(map_frames(lambda f: fn(f, *args, **kwargs), self))

    def filter(self, image_filter) -> "Clip":
        return Clip(map_frames(lambda f: f.filter(image_filter), self))

    def resize(self, size, resample=None, *args, **kwargs) -> "Clip":
        if resample is None:
            return Clip(map_frames(lambda f: f.resize(size, *args, **kwargs), self))
        return Clip(map_frames(lambda f: f.resize(size, resample, *args, **kwargs), self))

    def __getattr__(self, name):
        # Forward other Image methods/attributes (clip.convert("RGB"), clip.mode, ...).
        if name.startswith("_") or not len(self):
            raise AttributeError(name)
        attrs = [getattr(f, name) for f in self]
        if not callable(attrs[0]):
            return attrs[0]

        def per_frame(*args, **kwargs):
            out = map_frames(lambda a: a(*args, **kwargs), attrs)
            return Clip(out) if all(isinstance(o, Image.Image) for o in out) else out

        return per_frame


def as_clip(frames) -> Clip:
    return frames if isinstance(frames, Clip) else Clip(frames)


def per_frame(fn: Callable) -> Callable:
    """Wrap an image filter so it also accepts a Clip (applied to every frame)."""

    @functools.wraps(fn)
    def wrapper(img, *args, **kwargs):
        if isinstance(img, (Clip, list, tuple)):
            return Clip(map_frames(lambda f: fn(f, *args, **kwargs), img))
        return fn(img, *args, **kwargs)

    return wrapper
