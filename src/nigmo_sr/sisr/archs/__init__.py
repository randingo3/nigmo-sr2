"""SISR architectures. Add a new one by dropping in a module/folder and a
registry entry here."""
from .blindsr_unet import PRESETS, BlindSRUNet
from .dat import DAT, DAT_PRESETS
from .edsr import EDSRLite
from .factory import build_from_checkpoint, build_generator, infer_arch_and_config, make_generator
from .hat import HAT, HAT_PRESETS
from .plksr import PLKSR, PLKSR_PRESETS

ARCHS = {
    "edsr": EDSRLite,
    "blindsr_unet": BlindSRUNet,
    "plksr": PLKSR,
    "hat": HAT,
    "dat": DAT,
}

__all__ = [
    "ARCHS",
    "EDSRLite",
    "BlindSRUNet",
    "PLKSR",
    "HAT",
    "DAT",
    "PRESETS",
    "PLKSR_PRESETS",
    "HAT_PRESETS",
    "DAT_PRESETS",
    "make_generator",
    "build_generator",
    "build_from_checkpoint",
    "infer_arch_and_config",
]
