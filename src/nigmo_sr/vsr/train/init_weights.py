"""Initializing the VSR GAN trainer's networks from existing checkpoints."""
import os

import torch

from ...common.checkpoint import extract_generator_state, strip_prefixes


def _extract_g_state(obj):
    return extract_generator_state(obj, strip=())


def _strip_module(sd):
    return strip_prefixes({k: v for k, v in sd.items() if isinstance(v, torch.Tensor)})


def _looks_like_vsr(sd_keys):
    pfx = ("feat.", "trunk.", "ups.", "tail.")
    return any(k.startswith(pfx) for k in sd_keys)


def _looks_like_sisr(sd_keys):
    return any(k.startswith("head.") for k in sd_keys) and any(k.startswith("tail.") for k in sd_keys)


def load_sisr_into_vsr(G, path, device):
    """Lean SISR->VSR loader: head->feat.0, body->trunk, upsample->ups, tail->tail."""
    obj = torch.load(path, map_location=device)
    sisr = _strip_module(_extract_g_state(obj))
    gsd  = G.state_dict()
    mapped = {}

    # head -> feat.0
    for name in ("weight","bias"):
        sk, dk = f"head.{name}", f"feat.0.{name}"
        if sk in sisr and dk in gsd and sisr[sk].shape == gsd[dk].shape:
            mapped[dk] = sisr[sk]

    # body[i] -> trunk[i] (two convs: 0 and 2)
    i = 0
    while f"trunk.{i}.body.0.weight" in gsd and f"body.{i}.body.0.weight" in sisr:
        for a in ("0","2"):
            skw, skb = f"body.{i}.body.{a}.weight", f"body.{i}.body.{a}.bias"
            dkw, dkb = f"trunk.{i}.body.{a}.weight", f"trunk.{i}.body.{a}.bias"
            if skw in sisr and dkw in gsd and sisr[skw].shape == gsd[dkw].shape: mapped[dkw] = sisr[skw]
            if skb in sisr and dkb in gsd and sisr[skb].shape == gsd[dkb].shape: mapped[dkb] = sisr[skb]
        i += 1

    # tail.0.* (upsampler convs) -> ups.*
    src_up = sorted([k for k in sisr if k.startswith("tail.0.") and k.endswith(".weight")],
                    key=lambda k: int(k.split(".")[2]))
    dst_up = sorted([k for k in gsd  if k.startswith("ups.")     and k.endswith(".weight")],
                    key=lambda k: int(k.split(".")[1]))
    for sk, dk in zip(src_up, dst_up):
        if sisr[sk].shape == gsd[dk].shape:
            mapped[dk] = sisr[sk]
            bsk, bdk = sk.replace(".weight",".bias"), dk.replace(".weight",".bias")
            if bsk in sisr and bdk in gsd and sisr[bsk].shape == gsd[bdk].shape:
                mapped[bdk] = sisr[bsk]

    # tail.1.* (final conv) -> tail.*
    for name in ("weight","bias"):
        sk, dk = f"tail.1.{name}", f"tail.{name}"
        if sk in sisr and dk in gsd and sisr[sk].shape == gsd[dk].shape:
            mapped[dk] = sisr[sk]

    missing, unexpected = G.load_state_dict(mapped, strict=False)
    print(f"[SISR->VSR] copied {len(mapped)} tensors | missing={len(missing)} | unexpected={len(unexpected)}")


def load_pretrained_G_flex(G, path, device):
    obj = torch.load(path, map_location=device)
    sd  = _strip_module(_extract_g_state(obj))
    keys = sd.keys()
    # SISR first: EDSR checkpoints also contain "tail.*" keys, which made the
    # original VSR-first check swallow them (partial load, mapping never ran).
    if _looks_like_sisr(keys) and not any(k.startswith("feat.") for k in keys):
        load_sisr_into_vsr(G, path, device)
        print(f"[pretrained][SISR->VSR] mapped from {os.path.basename(path)}")
    elif _looks_like_vsr(keys):
        inc = G.load_state_dict(sd, strict=False)
        print(f"[pretrained][VSR] loaded: missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}")
    else:
        inc = G.load_state_dict(sd, strict=False)
        print(f"[pretrained][raw] loaded: missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}")


def load_pretrained_discriminators(D, Dt, path, device):
    obj = torch.load(path, map_location=device)
    d_sd = _strip_module(obj["D"]) if isinstance(obj, dict) and isinstance(obj.get("D"), dict) else None
    dt_sd = _strip_module(obj["Dt"]) if isinstance(obj, dict) and isinstance(obj.get("Dt"), dict) else None

    # Legacy single-discriminator VSR checkpoints stored the 9-ch temporal D under 'D'.
    if d_sd is not None and dt_sd is None:
        w = d_sd.get("blocks.0.0.weight_orig")
        if w is None:
            w = d_sd.get("blocks.0.0.weight")
        if isinstance(w, torch.Tensor) and w.ndim == 4 and w.shape[1] == 9:
            dt_sd, d_sd = d_sd, None
            print("[pretrained] legacy 9-ch 'D' checkpoint routed to temporal Dt.")

    if d_sd is not None:
        inc = D.load_state_dict(d_sd, strict=False)
        print(f"[pretrained][D] loaded: missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}")
    else:
        print("[pretrained][D] no 'D' found; skipped.")

    if dt_sd is not None:
        inc = Dt.load_state_dict(dt_sd, strict=False)
        print(f"[pretrained][Dt] loaded: missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}")
    else:
        print("[pretrained][Dt] no 'Dt' found; skipped.")
