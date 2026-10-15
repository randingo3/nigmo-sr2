"""PropVSR trunk-depth distillation: remapped initialization (+ optional short KD)."""
from .kd import default_distill_path, distill_propvsr
from .remap import depth_map, infer_trunk_depth, smart_depth_remap_pretrained

__all__ = ["distill_propvsr", "default_distill_path", "smart_depth_remap_pretrained", "infer_trunk_depth", "depth_map"]
