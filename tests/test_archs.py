"""State-dict compatibility + numerics for every architecture.

`keys` fixtures pin parameter/buffer names and shapes: if they change, old
checkpoints stop loading. `forward` fixtures pin outputs for name-seeded weights.
"""
import pytest
import torch

import impl
from helpers import seed_all, seeded_fill, state_signature, tensor_stats


def _frames(n, size, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [torch.rand(1, 3, size, size, generator=g) for _ in range(n)]


def _img(size, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(1, 3, size, size, generator=g)


# name -> (builder, kwargs, how to run it)
SPECS = {
    "sisr_edsr_x1": (impl.sisr_edsr, dict(scale=1, n_feats=16, n_resblocks=3), ("img", 24)),
    "sisr_edsr_x2": (impl.sisr_edsr, dict(scale=2, n_feats=16, n_resblocks=3), ("img", 24)),
    "sisr_edsr_x4": (impl.sisr_edsr, dict(scale=4, n_feats=16, n_resblocks=3), ("img", 24)),
    "sisr_edsr_x2_k5": (impl.sisr_edsr, dict(scale=2, n_feats=16, n_resblocks=2, k=5), ("img", 24)),
    "sisr_unet_tiny_x1": (impl.sisr_unet, dict(preset="tiny", scale=1), ("img", 32)),
    "sisr_unet_tiny_x2": (impl.sisr_unet, dict(preset="tiny", scale=2), ("img", 32)),
    "sisr_unet_tiny_x4": (impl.sisr_unet, dict(preset="tiny", scale=4), ("img", 32)),
    "sisr_unet_small_x2": (impl.sisr_unet, dict(preset="small", scale=2), ("keys_only",)),
    "sisr_unet_large_x2": (impl.sisr_unet, dict(preset="large", scale=2), ("keys_only",)),
    "sisr_unet_xl_x2": (impl.sisr_unet, dict(preset="xl", scale=2), ("keys_only",)),
    "vsr_vsrnet_x2": (impl.vsr_vsrnet, dict(scale=2, n_feats=16, n_resblocks=3, T=3, lr_train_crop=24), ("seq", 24, 3)),
    "vsr_vsrnet_x4": (impl.vsr_vsrnet, dict(scale=4, n_feats=16, n_resblocks=2, T=5, lr_train_crop=16), ("seq", 24, 5)),
    "vsr_propvsr_x2": (impl.vsr_propvsr, dict(scale=2, n_feats=16, n_resblocks=3, T=3), ("seq", 24, 3)),
    "vsr_propvsr_x4": (impl.vsr_propvsr, dict(scale=4, n_feats=16, n_resblocks=2, T=5, prop_blocks=1), ("seq", 24, 5)),
    "vsr_propvsr_causal_x2": (impl.vsr_propvsr, dict(scale=2, n_feats=16, n_resblocks=3, T=3, causal_post=True, causal_post_blocks=2), ("seq", 24, 3)),
    "vsr_bvsrpp_native_x1": (impl.vsr_bvsrpp, dict(scale=1, mid_channels=16, num_blocks=1, feat_blocks=1, reconstruction_blocks=1, deform_groups=4), ("clip", 64)),
    "vsr_bvsrpp_native_x2": (impl.vsr_bvsrpp, dict(scale=2, mid_channels=16, num_blocks=1, feat_blocks=1, reconstruction_blocks=1, deform_groups=4), ("clip", 64)),
    "vsr_bvsrpp_native_x4": (impl.vsr_bvsrpp, dict(scale=4, mid_channels=16, num_blocks=1, feat_blocks=1, reconstruction_blocks=1, deform_groups=4), ("clip", 64)),
    "vsr_bvsrpp_oq_x1": (impl.vsr_bvsrpp, dict(scale=1, mid_channels=16, num_blocks=1, feat_blocks=1, reconstruction_blocks=1, deform_groups=4, propagation_mode="output_quarter"), ("clip", 256)),
    "vsr_bvsrpp_oq_x2": (impl.vsr_bvsrpp, dict(scale=2, mid_channels=16, num_blocks=1, feat_blocks=1, reconstruction_blocks=1, deform_groups=4, propagation_mode="output_quarter"), ("clip", 128)),
    "vsr_bvsrpp_oq_x4": (impl.vsr_bvsrpp, dict(scale=4, mid_channels=16, num_blocks=1, feat_blocks=1, reconstruction_blocks=1, deform_groups=4, propagation_mode="output_quarter"), ("clip", 64)),
    "vsr_bvsrpp_default_x2": (impl.vsr_bvsrpp, dict(scale=2), ("keys_only",)),
    "disc_patch_rgb": (impl.patch_disc, dict(in_ch=3, base=16, n_layers=3), ("disc", 3)),
    "disc_patch_triplet": (impl.patch_disc, dict(in_ch=9, base=16, n_layers=3), ("disc", 9)),
}


def build(name):
    builder, kw, _ = SPECS[name]
    seed_all(0)
    return builder(**kw)


@pytest.mark.parametrize("name", sorted(SPECS))
def test_state_dict_keys(name, fixture_store):
    fixture_store.check(f"{name}.keys", state_signature(build(name)))


@pytest.mark.parametrize("name", sorted(n for n, s in SPECS.items() if s[2][0] != "keys_only"))
def test_forward(name, fixture_store):
    model = seeded_fill(build(name)).eval()
    run = SPECS[name][2]
    with torch.no_grad():
        if run[0] == "img":
            out = model(_img(run[1]))
        elif run[0] == "seq":
            # infer_sequence exercises the full window loop (and causal state).
            out = model.infer_sequence(_frames(5, run[1]), T=run[2])
        elif run[0] == "clip":
            out = model(torch.stack(_frames(3, run[1]), dim=1))  # [1,T,3,H,W]
        elif run[0] == "disc":
            logits, feats = model(torch.rand(1, run[1], 32, 32, generator=torch.Generator().manual_seed(3)), return_feats=True)
            out = torch.cat([logits.flatten()] + [f.flatten() for f in feats])
    fixture_store.check(f"{name}.forward", tensor_stats(out))


def test_propvsr_aux_and_state(fixture_store):
    model = seeded_fill(build("vsr_propvsr_causal_x2")).eval()
    frames = _frames(4, 24, seed=7)
    with torch.no_grad():
        out0, aux0, state = model(frames[:3], return_aux=True, return_state=True)
        out1, aux1 = model(frames[1:], return_aux=True, prev_post_feat=state, prev_lr=frames[1])
    fixture_store.check("propvsr_causal_step", {
        "out0": tensor_stats(out0), "out1": tensor_stats(out1), "state": tensor_stats(state),
        "gate": tensor_stats(aux1["post_gate"]), "fwd_flow": tensor_stats(aux0["fwd_flows"][1]),
    })
