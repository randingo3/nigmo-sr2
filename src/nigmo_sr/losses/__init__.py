"""Loss library shared by the SISR and VSR trainers."""
from .adversarial import d_hinge, feature_matching, g_hinge
from .composite import CompositeLoss
from .frequency import FrequencyLoss
from .gradient import GradientLoss
from .perceptual import PerceptualLoss
from .pixel import PixelLoss, charbonnier
from .temporal import GTTemporalHighFreqDeltaLoss, TemporalWarpConsistencyLoss

__all__ = [
    "CompositeLoss", "PixelLoss", "GradientLoss", "FrequencyLoss", "PerceptualLoss", "charbonnier",
    "d_hinge", "g_hinge", "feature_matching",
    "TemporalWarpConsistencyLoss", "GTTemporalHighFreqDeltaLoss",
]
