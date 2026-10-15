"""Incremental preview rendering for linear filter chains.

Each filter's output is cached under the exact text of all steps up to and
including it, so changing a parameter only re-runs that filter and the ones
after it (like a video editor). Only used for linear chains, where each step
depends on nothing but the previous image; results are identical to running
the whole script.
"""
from collections import OrderedDict
from typing import Callable, List, Optional, Tuple

from .chain import Chain, FilterBlock, call_text
from .sandbox import run_user_script


def linear_steps(chain: Chain) -> List[str]:
    """Expressions of the active filters, in order (the dialect's work variable is the input)."""
    w = chain.dialect.work
    return [call_text(b, w) for b in chain.blocks if isinstance(b, FilterBlock) and b.enabled]


def run_image_step(img, expr: str):
    out, _ = run_user_script(img, f"img = src_img\nimg = {expr}\nout_img = img\n")
    return out


class StepCache:
    """``run_step(input, expression) -> output`` runs one filter (image or clip)."""

    def __init__(self, max_items: int = 24, run_step: Optional[Callable] = None):
        self.max_items = max_items
        self.run_step = run_step or run_image_step
        self._items: "OrderedDict[Tuple, object]" = OrderedDict()

    def clear(self):
        self._items.clear()

    def longest_prefix(self, src, steps: List[str]):
        """``(n, output)`` for the longest cached prefix ``steps[:n]`` (``(0, src)`` if none)."""
        for i in range(len(steps), 0, -1):
            key = (id(src), tuple(steps[:i]))
            if key in self._items:
                self._items.move_to_end(key)
                return i, self._items[key]
        return 0, src

    def render(self, src, steps: List[str]):
        """Returns ``(image, steps_run)``."""
        start, img = self.longest_prefix(src, steps)
        for i in range(start, len(steps)):
            img = self.run_step(img, steps[i])
            self._items[(id(src), tuple(steps[:i + 1]))] = img
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)
        if not steps:
            img = src.copy() if hasattr(src, "copy") else src
        return img, len(steps) - start
