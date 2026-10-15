"""Lab chain -> training preset steps (for vsr/degradation/presets/training.py)."""
from typing import List, Tuple

from ...vsr.degradation.filter_specs import EXPORT_OPS, export_step
from ..degrade_lab.chain import Chain, CodeBlock, FilterBlock


def chain_to_steps(chain: Chain) -> Tuple[List[dict], List[str]]:
    """Active filters in order, with fixed values (widen the ranges in the file afterwards)."""
    steps, warnings = [], []
    for i, b in enumerate(chain.visible, 1):
        if not b.enabled:
            continue
        if isinstance(b, CodeBlock):
            warnings.append(f"Block {i}: custom code is not exported.")
        elif isinstance(b, FilterBlock):
            if b.spec_key not in EXPORT_OPS:
                warnings.append(f"Block {i}: {b.spec.label} has no training op.")
                continue
            steps.append(export_step(b.spec, b.params))
    return steps, warnings
