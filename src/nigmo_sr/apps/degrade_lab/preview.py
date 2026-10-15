"""Incremental preview rendering for linear filter chains.

Each filter's output is cached under the exact text of all steps up to and
including it, so changing a parameter only re-runs that filter and the ones
after it (like a video editor). Only used for linear chains, where each step
depends on nothing but the previous image; results are identical to running
the whole script.
"""
from collections import OrderedDict
from typing import List, Tuple

from .chain import Chain, FilterBlock, call_text
from .sandbox import run_user_script


def linear_steps(chain: Chain) -> List[str]:
    """Expressions of the active filters, in order (``img`` is the input)."""
    return [call_text(b, "img") for b in chain.blocks if isinstance(b, FilterBlock) and b.enabled]


class StepCache:
    def __init__(self, max_items: int = 24):
        self.max_items = max_items
        self._items: "OrderedDict[Tuple, object]" = OrderedDict()

    def clear(self):
        self._items.clear()

    def render(self, src, steps: List[str]):
        """Returns ``(image, steps_run)``."""
        start, img = 0, src
        for i in range(len(steps), 0, -1):
            key = (id(src), tuple(steps[:i]))
            if key in self._items:
                self._items.move_to_end(key)
                start, img = i, self._items[key]
                break
        for i in range(start, len(steps)):
            img, _ = run_user_script(img, f"img = src_img\nimg = {steps[i]}\nout_img = img\n")
            self._items[(id(src), tuple(steps[:i + 1]))] = img
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)
        return (img if steps else src.copy()), len(steps) - start
