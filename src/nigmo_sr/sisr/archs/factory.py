"""Build SISR generators from CLI args, from a config dict, or from a checkpoint.

Checkpoints written by this package carry ``arch`` metadata (see
``common.checkpoint.save_generator``). Older checkpoints are handled by
inferring the configuration from state-dict shapes.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import torch

from ...common.checkpoint import arch_from_checkpoint, extract_generator_state
from .blindsr_unet import PRESETS, BlindSRUNet
from .dat import DAT, DAT_PRESETS
from .edsr import EDSRLite
from .hat import HAT, HAT_PRESETS
from .plksr import PLKSR, PLKSR_PRESETS

_UNET_INT_OVERRIDES = ("base_ch", "bottleneck_depth", "cond_dim", "attn_heads", "attn_window", "attn_every")
_UNET_SEQ_OVERRIDES = ("enc_depths", "dec_depths", "ch_mults")


def unet_config_from_args(args) -> Dict[str, Any]:
    """Preset values, overridden by any non-zero/non-empty CLI value."""
    preset = getattr(args, "model_preset", "large")
    cfg = dict(PRESETS.get(preset, PRESETS["large"]))
    for key in _UNET_INT_OVERRIDES:
        cfg[key] = int(getattr(args, key, 0) or cfg[key])
    for key in _UNET_SEQ_OVERRIDES:
        cfg[key] = tuple(getattr(args, key, None) or cfg[key])
    cfg["dropout"] = float(getattr(args, "dropout", 0.0) or 0.0)
    cfg["expansion"] = float(getattr(args, "expansion", 2.0) or 2.0)
    cfg["dw_kernel_size"] = int(getattr(args, "dw_kernel_size", 5) or 5)
    cfg["upsample_mode"] = getattr(args, "upsample_mode", "pixelshuffle")
    cfg["use_rpb"] = bool(getattr(args, "use_rpb", False))
    cfg["use_shifted_window"] = bool(getattr(args, "use_shifted_window", False))
    cfg["icnr_init"] = bool(getattr(args, "icnr_init", False))
    return cfg


def plksr_config_from_args(args) -> Dict[str, Any]:
    """PLKSR preset values, overridden by any non-zero CLI value."""
    preset = getattr(args, "model_preset", "large")
    cfg = dict(PLKSR_PRESETS.get(preset, PLKSR_PRESETS["large"]))
    if getattr(args, "plk_dim", 0):
        cfg["dim"] = int(args.plk_dim)
    if getattr(args, "plk_n_blocks", 0):
        cfg["n_blocks"] = int(args.plk_n_blocks)
    if getattr(args, "plk_kernel_size", 0):
        cfg["kernel_size"] = int(args.plk_kernel_size)
    if getattr(args, "plk_split_ratio", 0.0):
        cfg["split_ratio"] = float(args.plk_split_ratio)
    if getattr(args, "plk_ccm_ratio", 0.0):
        cfg["ccm_ratio"] = float(args.plk_ccm_ratio)
    if getattr(args, "plk_no_ea", False):
        cfg["use_ea"] = False
    cfg["icnr_init"] = bool(getattr(args, "icnr_init", False))
    return cfg


def hat_config_from_args(args) -> Dict[str, Any]:
    """HAT preset values, overridden by any non-zero CLI value."""
    preset = getattr(args, "model_preset", "large")
    cfg = dict(HAT_PRESETS.get(preset, HAT_PRESETS["large"]))
    if getattr(args, "embed_dim", 0):
        cfg["embed_dim"] = int(args.embed_dim)
    if getattr(args, "window_size", 0):
        cfg["window_size"] = int(args.window_size)
    if getattr(args, "overlap_ratio", 0.0):
        cfg["overlap_ratio"] = float(args.overlap_ratio)
    cfg["icnr_init"] = bool(getattr(args, "icnr_init", False))
    cfg["use_checkpoint"] = bool(getattr(args, "use_checkpoint", False)) and not bool(getattr(args, "no_checkpoint", False))
    return cfg


def dat_config_from_args(args) -> Dict[str, Any]:
    """DAT preset values, overridden by any non-zero CLI value."""
    preset = getattr(args, "model_preset", "large")
    cfg = dict(DAT_PRESETS.get(preset, DAT_PRESETS["large"]))
    if getattr(args, "embed_dim", 0):
        cfg["embed_dim"] = int(args.embed_dim)
    sh = int(getattr(args, "split_h", 0) or cfg["split_size"][0])
    sw = int(getattr(args, "split_w", 0) or cfg["split_size"][1])
    cfg["split_size"] = (sh, sw)
    cfg["icnr_init"] = bool(getattr(args, "icnr_init", False))
    cfg["use_checkpoint"] = bool(getattr(args, "use_checkpoint", False)) and not bool(getattr(args, "no_checkpoint", False))
    return cfg


def make_generator(args):
    """Generator for ``--arch edsr|blindsr_unet|plksr|hat|dat`` (+ the matching size flags)."""
    arch = getattr(args, "arch", "edsr")
    if arch == "edsr":
        return EDSRLite(
            scale=args.scale,
            n_feats=args.n_feats,
            n_resblocks=args.n_resblocks,
            k=getattr(args, "kernelsize", 3),
            global_residual=bool(getattr(args, "global_residual", False)),
            upsample_act=bool(getattr(args, "upsample_act", False)),
        )
    if arch == "plksr":
        return PLKSR(scale=args.scale, in_ch=3, out_ch=3, **plksr_config_from_args(args))
    if arch == "hat":
        return HAT(scale=args.scale, in_ch=3, out_ch=3, **hat_config_from_args(args))
    if arch == "dat":
        return DAT(scale=args.scale, in_ch=3, out_ch=3, **dat_config_from_args(args))
    if arch != "blindsr_unet":
        raise ValueError(f"Unknown arch: {arch}")
    return BlindSRUNet(scale=args.scale, in_ch=3, out_ch=3, **unet_config_from_args(args))


def build_generator(cfg: Dict[str, Any]) -> torch.nn.Module:
    """Build from an ``arch_config()`` dict or an inferred-config dict."""
    arch = cfg.get("name") or cfg.get("arch")
    if arch == "edsr":
        return EDSRLite(
            scale=cfg["scale"],
            n_feats=cfg["n_feats"],
            n_resblocks=cfg["n_resblocks"],
            in_ch=cfg.get("in_ch", 3),
            out_ch=cfg.get("out_ch", 3),
            k=cfg.get("k", cfg.get("kernelsize", 3)),
            global_residual=bool(cfg.get("global_residual", False)),
            upsample_act=bool(cfg.get("upsample_act", False)),
        )
    if arch == "blindsr_unet":
        return BlindSRUNet(
            scale=cfg["scale"],
            in_ch=cfg.get("in_ch", 3),
            out_ch=cfg.get("out_ch", 3),
            base_ch=cfg["base_ch"],
            ch_mults=tuple(cfg["ch_mults"]),
            enc_depths=tuple(cfg["enc_depths"]),
            bottleneck_depth=cfg["bottleneck_depth"],
            dec_depths=tuple(cfg["dec_depths"]),
            cond_dim=cfg["cond_dim"],
            expansion=cfg["expansion"],
            dw_kernel_size=cfg["dw_kernel_size"],
            attn_heads=cfg["attn_heads"],
            attn_window=cfg["attn_window"],
            attn_every=cfg["attn_every"],
            dropout=cfg.get("dropout", 0.0),
            upsample_mode=cfg["upsample_mode"],
            use_rpb=bool(cfg.get("use_rpb", False)),
            use_shifted_window=bool(cfg.get("use_shifted_window", False)),
        )
    if arch == "plksr":
        return PLKSR(
            scale=cfg["scale"],
            in_ch=cfg.get("in_ch", 3),
            out_ch=cfg.get("out_ch", 3),
            dim=cfg["dim"],
            n_blocks=cfg["n_blocks"],
            kernel_size=cfg["kernel_size"],
            split_ratio=cfg["split_ratio"],
            ccm_ratio=cfg.get("ccm_ratio", 2.0),
            use_ea=bool(cfg.get("use_ea", True)),
            global_residual=bool(cfg.get("global_residual", True)),
        )
    if arch == "hat":
        return HAT(
            scale=cfg["scale"],
            in_ch=cfg.get("in_ch", 3),
            out_ch=cfg.get("out_ch", 3),
            embed_dim=cfg["embed_dim"],
            depths=tuple(cfg["depths"]),
            num_heads=tuple(cfg["num_heads"]),
            window_size=cfg["window_size"],
            mlp_ratio=cfg.get("mlp_ratio", 2.0),
            overlap_ratio=cfg.get("overlap_ratio", 0.5),
            compress_ratio=cfg.get("compress_ratio", 3),
            squeeze_factor=cfg.get("squeeze_factor", 30),
            cab_scale=cfg.get("cab_scale", 0.01),
            global_residual=bool(cfg.get("global_residual", True)),
        )
    if arch == "dat":
        return DAT(
            scale=cfg["scale"],
            in_ch=cfg.get("in_ch", 3),
            out_ch=cfg.get("out_ch", 3),
            embed_dim=cfg["embed_dim"],
            depths=tuple(cfg["depths"]),
            num_heads=tuple(cfg["num_heads"]),
            split_size=tuple(cfg["split_size"]),
            expansion_factor=cfg.get("expansion_factor", 2.0),
            global_residual=bool(cfg.get("global_residual", True)),
        )
    raise ValueError(f"Unknown SISR arch: {arch!r}")


# --------------------------------------------------------------------------
# State-dict inference for checkpoints without ``arch`` metadata
# --------------------------------------------------------------------------

def infer_edsr_from_state(sd: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    sd = dict(sd)
    head_w = None
    for k in ("head.weight", "model.head.weight"):
        if k in sd:
            head_w = sd[k]
            break
    if head_w is None:
        for k in list(sd.keys()):
            if k.endswith("head.weight"):
                pref = k.split("head.weight")[0]
                sd = {kk.replace(pref, "", 1): vv for kk, vv in sd.items()}
                head_w = sd["head.weight"]
                break
    if head_w is None:
        raise RuntimeError("Could not infer EDSR config from checkpoint")

    n_feats = int(head_w.shape[0])
    body_ids = set()
    for k in sd.keys():
        if k.startswith("body."):
            parts = k.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                body_ids.add(int(parts[1]))
    n_resblocks = (max(body_ids) + 1) if body_ids else 0

    # Each x2 stage is one conv in the upsampler (tail.0); x1 has none.
    up_idxs = sorted({int(k.split(".")[2]) for k in sd.keys() if k.startswith("tail.0.") and k.endswith(".weight")})
    n_up = len(up_idxs)
    scale = 2 ** n_up
    k = int(head_w.shape[-1])
    cfg = dict(arch="edsr", scale=scale, n_feats=n_feats, n_resblocks=n_resblocks, kernelsize=k)
    if n_up >= 2 and (up_idxs[1] - up_idxs[0]) == 3:
        cfg["upsample_act"] = True
    return cfg


def infer_unet_from_state(sd: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {"arch": "blindsr_unet"}

    stem_w = sd["stem.0.weight"]
    base_ch = int(stem_w.shape[0])
    cfg["base_ch"] = base_ch

    down1_w = sd["down1.op.0.weight"]
    down2_w = sd["down2.op.0.weight"]
    dims = [base_ch, int(down1_w.shape[0]), int(down2_w.shape[0])]
    cfg["ch_mults"] = tuple(d // base_ch for d in dims)

    def count_stage(prefix: str) -> int:
        idxs = []
        for k in sd.keys():
            if k.startswith(prefix):
                parts = k.split(".")
                if len(parts) > 2 and parts[1] == "blocks" and parts[2].isdigit():
                    idxs.append(int(parts[2]))
        return (max(idxs) + 1) if idxs else 0

    cfg["enc_depths"] = (count_stage("enc1.blocks."), count_stage("enc2.blocks."), count_stage("enc3.blocks."))
    cfg["dec_depths"] = (count_stage("dec2.blocks."), count_stage("dec1.blocks."))
    bottleneck_depth = count_stage("bottleneck.blocks.")
    cfg["bottleneck_depth"] = bottleneck_depth

    cond_dim = int(sd["deg_encoder.proj.1.weight"].shape[0])
    cfg["cond_dim"] = cond_dim
    cfg["dw_kernel_size"] = int(sd["enc1.blocks.0.dw.weight"].shape[-1])
    hidden2 = int(sd["enc1.blocks.0.pw1.weight"].shape[0])
    dim = int(sd["enc1.blocks.0.pw1.weight"].shape[1])
    cfg["expansion"] = float(hidden2 // 2) / float(dim)
    cfg["dropout"] = 0.0

    attn_blocks = []
    for k in sd.keys():
        if k.startswith("bottleneck.blocks.") and ".attn.qkv.weight" in k:
            parts = k.split(".")
            if len(parts) > 2 and parts[2].isdigit():
                attn_blocks.append(int(parts[2]))
    attn_blocks = sorted(set(attn_blocks))
    if attn_blocks:
        cfg["attn_every"] = attn_blocks[1] - attn_blocks[0] if len(attn_blocks) > 1 else 1
        preset_heads = None
        for p in PRESETS.values():
            if p["base_ch"] == base_ch and p["cond_dim"] == cond_dim and p["bottleneck_depth"] == bottleneck_depth:
                preset_heads = p["attn_heads"]
                cfg["attn_window"] = p["attn_window"]
                break
        cfg["attn_heads"] = preset_heads or 8
        cfg.setdefault("attn_window", 8)
    else:
        cfg["attn_every"] = 0
        cfg["attn_heads"] = 8
        cfg["attn_window"] = 8

    if "sr_head.0.weight" in sd:
        # pixelshuffle head: [conv, PS, GELU] per x2 stage, then a final conv.
        n_convs = len({int(k.split(".")[1]) for k in sd if k.startswith("sr_head.") and k.endswith(".weight")})
        cfg["scale"] = 2 ** (n_convs - 1)
        cfg["upsample_mode"] = "pixelshuffle"
    else:
        # Interp heads carry no scale information; x2 was the only one trained.
        cfg["upsample_mode"] = "interp"
        cfg["scale"] = 2 if ("out_scale" in sd and "sr_head.2.weight" in sd) else 1

    if any(".attn.relative_position_bias_table" in k for k in sd):
        cfg["use_rpb"] = True
        for k, v in sd.items():
            if ".attn.relative_position_bias_table" in k:
                ws_from_rpb = (int(round(v.shape[0] ** 0.5)) + 1) // 2
                cfg["attn_window"] = ws_from_rpb
                cfg["attn_heads"] = int(v.shape[1])
                break

    matched_preset = None
    for name, p in PRESETS.items():
        if (
            p["base_ch"] == cfg["base_ch"]
            and p["ch_mults"] == cfg["ch_mults"]
            and p["enc_depths"] == cfg["enc_depths"]
            and p["bottleneck_depth"] == cfg["bottleneck_depth"]
            and p["dec_depths"] == cfg["dec_depths"]
            and p["cond_dim"] == cfg["cond_dim"]
        ):
            matched_preset = name
            break
    cfg["model_preset"] = matched_preset or "custom"
    return cfg


def infer_plksr_from_state(sd: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    head_w = sd["head.weight"]
    dim = int(head_w.shape[0])
    in_ch = int(head_w.shape[1])
    block_ids = {
        int(k.split(".")[1])
        for k in sd.keys()
        if k.startswith("blocks.") and len(k.split(".")) > 2 and k.split(".")[1].isdigit()
    }
    n_blocks = (max(block_ids) + 1) if block_ids else 0
    lk_w = sd["blocks.0.lk.conv.weight"]
    split_dim = int(lk_w.shape[0])
    kernel_size = int(lk_w.shape[-1])
    ccm_hidden = int(sd["blocks.0.channel_mixer.conv1.weight"].shape[0])
    use_ea = "blocks.0.attn.f.weight" in sd
    if "to_img.0.weight" in sd:
        out_sq = int(sd["to_img.0.weight"].shape[0])
        out_ch = in_ch
        scale = int(round((out_sq / max(1, out_ch)) ** 0.5))
    else:
        out_ch = int(sd["to_img.weight"].shape[0])
        scale = 1
    return dict(
        arch="plksr",
        scale=scale,
        in_ch=in_ch,
        out_ch=out_ch,
        dim=dim,
        n_blocks=n_blocks,
        kernel_size=kernel_size,
        split_ratio=float(split_dim) / float(dim),
        ccm_ratio=float(ccm_hidden) / float(dim),
        use_ea=use_ea,
        global_residual=True,
    )


def _infer_transformer_groups(sd: Dict[str, torch.Tensor]):
    group_ids = sorted({
        int(k.split(".")[1])
        for k in sd.keys()
        if k.startswith("groups.") and len(k.split(".")) > 2 and k.split(".")[1].isdigit()
    })
    depths = []
    for g in group_ids:
        pref = f"groups.{g}.blocks."
        b_ids = {
            int(k.split(".")[3])
            for k in sd.keys()
            if k.startswith(pref) and len(k.split(".")) > 4 and k.split(".")[3].isdigit()
        }
        depths.append((max(b_ids) + 1) if b_ids else 0)
    up_convs = sorted({
        int(k.split(".")[1])
        for k in sd.keys()
        if k.startswith("upsample.") and k.endswith(".weight")
    })
    scale = 2 ** len(up_convs)
    return group_ids, depths, scale


def infer_hat_from_state(sd: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    embed_dim = int(sd["conv_first.weight"].shape[0])
    in_ch = int(sd["conv_first.weight"].shape[1])
    out_ch = int(sd["conv_last.weight"].shape[0])
    group_ids, depths, scale = _infer_transformer_groups(sd)

    num_heads = []
    window_size = 8
    overlap_ratio = 0.5
    for g in group_ids:
        rpb = sd[f"groups.{g}.blocks.0.attn.relative_position_bias_table"]
        num_heads.append(int(rpb.shape[1]))
        if g == group_ids[0]:
            window_size = (int(round(rpb.shape[0] ** 0.5)) + 1) // 2
            ocab_rpb = sd[f"groups.{g}.overlap_attn.relative_position_bias_table"]
            span_o = int(round(ocab_rpb.shape[0] ** 0.5))
            ws_o = span_o - window_size + 1
            overlap_ratio = float(ws_o - window_size) / float(window_size)

    mlp_hidden = int(sd["groups.0.blocks.0.mlp.fc1.weight"].shape[0])
    cab_mid = int(sd["groups.0.blocks.0.conv_block.cab.0.weight"].shape[0])
    se_mid = int(sd["groups.0.blocks.0.conv_block.cab.3.net.1.weight"].shape[0])
    return dict(
        arch="hat",
        scale=scale,
        in_ch=in_ch,
        out_ch=out_ch,
        embed_dim=embed_dim,
        depths=depths,
        num_heads=num_heads,
        window_size=window_size,
        mlp_ratio=float(mlp_hidden) / float(embed_dim),
        overlap_ratio=overlap_ratio,
        compress_ratio=max(1, int(round(embed_dim / max(1, cab_mid)))),
        squeeze_factor=max(1, int(round(embed_dim / max(1, se_mid)))),
        cab_scale=0.01,
        global_residual=True,
    )


def infer_dat_from_state(sd: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    embed_dim = int(sd["conv_first.weight"].shape[0])
    in_ch = int(sd["conv_first.weight"].shape[1])
    out_ch = int(sd["conv_last.weight"].shape[0])
    group_ids, depths, scale = _infer_transformer_groups(sd)

    num_heads = []
    for g in group_ids:
        temp_key = f"groups.{g}.blocks.1.attn.temperature"
        if temp_key in sd:
            num_heads.append(int(sd[temp_key].shape[0]))
        else:
            num_heads.append(4)
    ffn_hidden = int(sd["groups.0.blocks.0.ffn.fc1.weight"].shape[0])
    split_size = (8, 32) if embed_dim >= 144 else (8, 16)
    return dict(
        arch="dat",
        scale=scale,
        in_ch=in_ch,
        out_ch=out_ch,
        embed_dim=embed_dim,
        depths=depths,
        num_heads=num_heads,
        split_size=list(split_size),
        expansion_factor=float(ffn_hidden) / float(embed_dim),
        global_residual=True,
    )


def infer_arch_and_config(sd: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    if any(k.startswith("groups.") and ".overlap_attn." in k for k in sd.keys()):
        return infer_hat_from_state(sd)
    if any(k.startswith("groups.") and ".attn.lepe_h." in k for k in sd.keys()):
        return infer_dat_from_state(sd)
    if any(k.startswith("blocks.") and ".lk.conv.weight" in k for k in sd.keys()):
        return infer_plksr_from_state(sd)
    if any(k.startswith("deg_encoder.") for k in sd.keys()) or "stem.0.weight" in sd:
        return infer_unet_from_state(sd)
    return infer_edsr_from_state(sd)


def build_from_checkpoint(obj, force_arch: str = "auto") -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Return ``(model_with_weights_loaded, config)`` for any SISR checkpoint."""
    sd = extract_generator_state(obj)
    cfg = arch_from_checkpoint(obj) or infer_arch_and_config(sd)
    arch = cfg.get("name") or cfg.get("arch")
    if force_arch != "auto" and force_arch != arch:
        raise ValueError(f"Checkpoint looks like arch={arch}, but --arch={force_arch} was requested")
    model = build_generator(cfg)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "State dict mismatch while loading generator.\n"
            f"Missing keys: {missing[:20]}{' ...' if len(missing) > 20 else ''}\n"
            f"Unexpected keys: {unexpected[:20]}{' ...' if len(unexpected) > 20 else ''}\n"
            f"Config: {cfg}"
        )
    return model, cfg
