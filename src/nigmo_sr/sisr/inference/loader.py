import torch

from ...common.checkpoint import load_checkpoint
from ..archs import build_from_checkpoint


def load_generator(ckpt_path: str, device: str, force_arch: str = "auto"):
    """Returns ``(G, scale, config)`` for any SISR checkpoint (arch auto-detected)."""
    G, cfg = build_from_checkpoint(load_checkpoint(ckpt_path, map_location="cpu"), force_arch=force_arch)
    G = G.to(device).eval()
    arch = cfg.get("name") or cfg.get("arch")
    scale = int(cfg["scale"])
    if arch == "edsr":
        print(f"Loaded EDSR | scale x{scale}, feats {cfg['n_feats']}, resblocks {cfg['n_resblocks']}, "
              f"k {cfg.get('k', cfg.get('kernelsize'))}")
    elif arch == "plksr":
        print(f"Loaded PLKSR | scale x{scale}, dim {cfg['dim']}, blocks {cfg['n_blocks']}, "
              f"k {cfg['kernel_size']}, split {cfg['split_ratio']}, ea {cfg.get('use_ea', True)}")
    elif arch == "hat":
        print(f"Loaded HAT | scale x{scale}, dim {cfg['embed_dim']}, depths {cfg['depths']}, "
              f"heads {cfg['num_heads']}, win {cfg['window_size']}, overlap {cfg.get('overlap_ratio', 0.5)}")
    elif arch == "dat":
        print(f"Loaded DAT | scale x{scale}, dim {cfg['embed_dim']}, depths {cfg['depths']}, "
              f"heads {cfg['num_heads']}, split {cfg['split_size']}")
    else:
        preset = f"preset {cfg['model_preset']}, " if "model_preset" in cfg else ""
        print(f"Loaded BlindSRUNet | scale x{scale}, {preset}"
              f"base_ch {cfg['base_ch']}, enc {cfg['enc_depths']}, bottleneck {cfg['bottleneck_depth']}, "
              f"dec {cfg['dec_depths']}, cond_dim {cfg['cond_dim']}, attn_every {cfg['attn_every']}")
    return G, scale, cfg


def prepare_for_inference(G, *, channels_last: bool = False, compile: bool = False):
    if channels_last:
        G = G.to(memory_format=torch.channels_last)
    if compile:
        try:
            G = torch.compile(G)
            print("Compiled generator with torch.compile()")
        except Exception as e:
            print(f"torch.compile failed (continuing without): {e}")
    return G
