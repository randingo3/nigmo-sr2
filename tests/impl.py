"""Adapter between the regression tests and the code under test.

Phase 0: points at the original flat SISR/ and VSR/ scripts. As code moves
into the nigmo_sr package these functions are re-pointed; the tests and the
fixtures they compare against stay unchanged.
"""
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import torchvision

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "SISR", REPO / "VSR", REPO / "SISR" / "degradation_modules"):
    if str(p) not in sys.path:
        sys.path.append(str(p))


def _m(name):
    return importlib.import_module(name)


def _no_download_vgg(module):
    module.vgg19 = lambda weights=None: torchvision.models.vgg19(weights=None)


# ----------------------------------------------------------------- archs
def sisr_edsr(**kw):
    from nigmo_sr.sisr.archs import EDSRLite
    return EDSRLite(**kw)


def sisr_unet(preset, scale):
    from nigmo_sr.sisr.archs import make_generator
    return make_generator(SimpleNamespace(arch="blindsr_unet", model_preset=preset, scale=scale))


def sisr_make_generator(args):
    from nigmo_sr.sisr.archs import make_generator
    return make_generator(args)


def vsr_vsrnet(**kw):
    from nigmo_sr.vsr.archs import VSRNet
    return VSRNet(**kw)


def vsr_propvsr(**kw):
    from nigmo_sr.vsr.archs import PropVSRNet
    return PropVSRNet(**kw)


def vsr_bvsrpp(**kw):
    from nigmo_sr.vsr.archs import BasicVSRPP
    return BasicVSRPP(**kw)


def vsr_build_from_checkpoint(obj, overrides=None):
    from nigmo_sr.vsr.archs import build_from_checkpoint
    return build_from_checkpoint(obj, overrides)


def patch_disc(**kw):
    from nigmo_sr.discriminators import PatchDiscriminator
    return PatchDiscriminator(**kw)


# ----------------------------------------------------------------- losses / metrics
def sisr_pixel_loss(mode):
    from nigmo_sr.losses import PixelLoss
    return PixelLoss(mode)


def sisr_gradient_loss(mode):
    from nigmo_sr.losses import GradientLoss
    return GradientLoss(mode, variant="xy")


def sisr_frequency_loss(cutoff, mode):
    from nigmo_sr.losses import FrequencyLoss
    return FrequencyLoss(cutoff, mode, variant="spectrum")


def sisr_composite(**kw):
    from nigmo_sr.losses import CompositeLoss
    return CompositeLoss(**kw, variant="sisr", perceptual_pretrained=False)


def vsr_gradient_loss():
    from nigmo_sr.losses import GradientLoss
    return GradientLoss(variant="magnitude")


def vsr_frequency_loss(cutoff, mode):
    from nigmo_sr.losses import FrequencyLoss
    return FrequencyLoss(cutoff, mode, variant="highpass")


def vsr_composite(**kw):
    from nigmo_sr.losses import CompositeLoss
    return CompositeLoss(**kw, variant="vsr", perceptual_pretrained=False)


def perceptual_loss():
    from nigmo_sr.losses import PerceptualLoss
    return PerceptualLoss("sisr", pretrained=False)


def vsr_perceptual_loss():
    from nigmo_sr.losses import PerceptualLoss
    return PerceptualLoss("vsr", pretrained=False)


def temporal_warp_loss(**kw):
    from nigmo_sr.losses import TemporalWarpConsistencyLoss
    return TemporalWarpConsistencyLoss(**kw)


def hf_delta_loss(**kw):
    from nigmo_sr.losses import GTTemporalHighFreqDeltaLoss
    return GTTemporalHighFreqDeltaLoss(**kw)


def adversarial():
    from nigmo_sr.losses import d_hinge, feature_matching, g_hinge
    return d_hinge, g_hinge, feature_matching


def fidelity():
    from nigmo_sr.metrics import psnr, ssim
    return psnr, ssim


# ----------------------------------------------------------------- degradation
def degrade_from_hr(img, size, seed):
    from nigmo_sr.sisr.degradation import degrade_from_hr as f
    return f(img, size, seed=seed)


def training_presets():
    from nigmo_sr.sisr.degradation import load_training_presets
    return load_training_presets()


def degrade_with_preset(img, size, preset, seed):
    from nigmo_sr.sisr.degradation import degrade_for_sisr, seed_context
    with seed_context(seed):
        return degrade_for_sisr(img, size, preset_name=preset)


def apply_step(img, step, out_size=None):
    from nigmo_sr.sisr.degradation import apply_step as f
    log = {}
    return f(img, step, log, out_size), log


def filters():
    from nigmo_sr.sisr.degradation import filters as f
    return f


def lab_scripts():
    from nigmo_sr.apps.degrade_lab.preset_store import BUILTIN_PRESETS
    from nigmo_sr.sisr.degradation.presets import load_lab_scripts
    return {**BUILTIN_PRESETS, **load_lab_scripts()}


def script_to_degrade_steps(script):
    from nigmo_sr.apps.degrade_lab.script_compiler import script_to_degrade_steps as f
    return f(script)


def format_degrade_preset_entry(name, desc, steps):
    from nigmo_sr.apps.degrade_lab.script_compiler import format_degrade_preset_entry as f
    return f(name, desc, steps)


# ----------------------------------------------------------------- datasets
def paired_sisr_ds(**kw):
    from nigmo_sr.sisr.data import PairedSISRDataset
    return PairedSISRDataset(**kw)


def hr_only_sisr_ds(**kw):
    from nigmo_sr.sisr.data import HROnlySISRDataset
    return HROnlySISRDataset(**kw)


def synthetic_sisr_ds(**kw):
    from nigmo_sr.sisr.data import TileSRDataset
    return TileSRDataset(**kw)


def vsr_window_ds(*a, **kw):
    from nigmo_sr.vsr.data import PairedVSRSeqDataset
    return PairedVSRSeqDataset(*a, **kw)


def vsr_window_val_ds(*a, **kw):
    from nigmo_sr.vsr.data import ValVSRSequenceLoader
    return ValVSRSequenceLoader(*a, **kw)


def vsr_clip_ds(*a, **kw):
    from nigmo_sr.vsr.data import BasicVSRPPClipDataset
    return BasicVSRPPClipDataset(*a, **kw)


def vsr_clip_val_ds(*a, **kw):
    from nigmo_sr.vsr.data import BasicVSRPPValDataset
    return BasicVSRPPValDataset(*a, **kw)


# ----------------------------------------------------------------- inference / weights
def sisr_forward_tiled(G, img, **kw):
    from nigmo_sr.sisr.inference.tiling import forward_tiled_batched
    return forward_tiled_batched(G, img, **kw)


def sisr_infer_arch(state_dict):
    from nigmo_sr.sisr.archs import infer_arch_and_config
    return infer_arch_and_config(state_dict)


def sisr_build_from_checkpoint(obj, force_arch="auto"):
    from nigmo_sr.sisr.archs import build_from_checkpoint
    return build_from_checkpoint(obj, force_arch)


def vsr_stream(model, frames, **kw):
    from nigmo_sr.vsr.inference.sliding import stream_sequence_SR_fast
    return stream_sequence_SR_fast(model, frames, **kw)


def bvsrpp_chunked(model, frames, **kw):
    from nigmo_sr.vsr.inference.chunked import infer_sequence_chunked
    return infer_sequence_chunked(model, frames, **kw)


def load_sisr_into_vsr(G, path):
    from nigmo_sr.vsr.train.init_weights import load_sisr_into_vsr as f
    return f(G, path, "cpu")


def smart_depth_remap(G, path):
    from nigmo_sr.vsr.distill import smart_depth_remap_pretrained
    return smart_depth_remap_pretrained(G, path)


def bvsrpp_load_pretrained_flexible(model, obj):
    from nigmo_sr.vsr.archs.basicvsrpp import load_pretrained_flexible
    return load_pretrained_flexible(model, obj)
