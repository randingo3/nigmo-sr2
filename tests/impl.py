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
    return _m("sisr_model").EDSRLite(**kw)


def sisr_unet(preset, scale):
    m = _m("sisr_model")
    args = SimpleNamespace(arch="blindsr_unet", model_preset=preset, scale=scale)
    return m.make_generator(args)


def sisr_make_generator(args):
    return _m("sisr_model").make_generator(args)


def vsr_vsrnet(**kw):
    return _m("vsr_model").VSRNet(**kw)


def vsr_propvsr(**kw):
    return _m("vsr_model").PropVSRNet(**kw)


def vsr_bvsrpp(**kw):
    return _m("basicvsrpp_model").BasicVSRPlusPlusRepo(**kw)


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
    return _m("degradation_modules.sisr_random_degrade").degrade_from_hr(img, size, seed=seed)


def training_presets():
    return _m("degradation_modules.degrade_presets").PRESETS


def degrade_with_preset(img, size, preset, seed):
    seed_ctx = _m("degradation_modules.sisr_random_degrade")._seed_context
    pipe = _m("degradation_modules.random_degrade_wpresets")
    with seed_ctx(seed):
        return pipe.degrade_for_sisr(img, size, preset_name=preset)


def filters():
    return _m("degradation_modules.degrade_filters")


def lab_scripts():
    lab = _m("image_script_lab")
    return {**lab.BUILTIN_PRESETS, **_m("all_presets").APP_PRESETS}


def script_to_degrade_steps(script):
    return _m("image_script_lab").script_to_degrade_steps(script)


def format_degrade_preset_entry(name, desc, steps):
    return _m("image_script_lab").format_degrade_preset_entry(name, desc, steps)


# ----------------------------------------------------------------- datasets
def paired_sisr_ds(**kw):
    return _m("sisr_data_paired").PairedSISRDataset(**kw)


def hr_only_sisr_ds(**kw):
    return _m("sisr_data_unpaired").UnpairedSISRDataset(**kw)


def synthetic_sisr_ds(**kw):
    return _m("sisr_data").TileSRDataset(**kw)


def vsr_window_ds(*a, **kw):
    return _m("vsr_data_paired").PairedVSRSeqDataset(*a, **kw)


def vsr_window_val_ds(*a, **kw):
    return _m("vsr_data_paired").ValVSRSequenceLoader(*a, **kw)


def vsr_clip_ds(*a, **kw):
    return _m("basicvsrpp_data").BasicVSRPPClipDataset(*a, **kw)


def vsr_clip_val_ds(*a, **kw):
    return _m("basicvsrpp_data").BasicVSRPPValDataset(*a, **kw)


# ----------------------------------------------------------------- inference / weights
def sisr_forward_tiled(G, img, **kw):
    return _m("infer_sisr_gan_unet").forward_tiled_batched(G, img, **kw)


def sisr_infer_arch(state_dict):
    return _m("infer_sisr_gan_unet").infer_arch_and_config(state_dict)


def vsr_stream(model, frames, **kw):
    return _m("vsr_infer_fast").stream_sequence_SR_fast(model, frames, **kw)


def bvsrpp_chunked(model, frames, **kw):
    return _m("basicvsrpp_infer_fast").infer_sequence_chunked(model, frames, **kw)


def load_sisr_into_vsr(G, path):
    return _m("train_vsr_gan").load_sisr_into_vsr(G, path, "cpu")


def smart_depth_remap(G, path):
    return _m("distill").smart_depth_remap_pretrained(G, path)


def bvsrpp_load_pretrained_flexible(model, obj):
    return _m("basicvsrpp_model").load_pretrained_flexible(model, obj)
