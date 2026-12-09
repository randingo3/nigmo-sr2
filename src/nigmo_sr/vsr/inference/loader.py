"""Load any VSR checkpoint for inference (optionally distilling a shallower PropVSR first)."""
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch

from ...common.checkpoint import extract_generator_state, load_checkpoint
from ...common.runtime import setup_model
from ..archs import build_from_checkpoint, resolve_config, trunk_depth


@dataclass
class DistillOptions:
    lr_root: str = "LR"
    steps: int = 100
    crop: int = 64
    lr: float = 2e-5
    out: str = ""
    rebuild: bool = False
    seed: int = 1234


def load_vsr_model(weights: str, device: torch.device, precision: str = "fp16",
                   overrides: Optional[Dict[str, Any]] = None, distill: Optional[DistillOptions] = None,
                   fallbacks: Optional[Dict[str, Any]] = None):
    """Returns ``(model, config)``.

    The architecture comes from the checkpoint (metadata, else state dict);
    ``overrides`` (CLI values that were actually given) win. For PropVSR, an
    ``n_resblocks`` override smaller than the checkpoint depth requires
    ``distill`` and produces a cached depth-remapped (+KD) student.
    """
    print(f"[load] loading generator from: {weights}")
    obj = load_checkpoint(weights, map_location="cpu")
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
    sd = extract_generator_state(obj, strip=("module.", "generator."))
    cfg = resolve_config(obj, sd, overrides, fallbacks)

    if cfg["name"] == "propvsr":
        teacher_blocks = trunk_depth(sd)
        print(f"[load] checkpoint PropVSR trunk depth: {teacher_blocks} blocks")
        student_blocks = int(overrides.get("n_resblocks", teacher_blocks))
        if student_blocks < teacher_blocks:
            if distill is None:
                raise ValueError(
                    f"--n_resblocks {student_blocks} is smaller than the checkpoint's {teacher_blocks} blocks; "
                    "add --distill to build a shallower student, or drop --n_resblocks.")
            from ..distill import distill_propvsr
            G, cache_path, ran_kd = distill_propvsr(
                teacher_state=sd, source_weights=weights, lr_root=distill.lr_root, scale=cfg["scale"],
                n_feats=cfg["n_feats"], teacher_blocks=teacher_blocks, student_blocks=student_blocks,
                T=cfg.get("T", 5), device=device, steps=max(0, distill.steps), crop=max(0, distill.crop),
                lr=distill.lr, out_path=(distill.out or None), rebuild=distill.rebuild, seed=distill.seed,
                causal_post=bool(cfg.get("causal_post", False)), causal_post_blocks=int(cfg.get("causal_post_blocks", 3)),
                flow_units=str(cfg.get("flow_units", "normalized")),
            )
            print(f"[distill] {'KD completed' if ran_kd else 'student cache loaded'} | "
                  f"student={student_blocks} blocks | {cache_path}")
            return setup_model(G, device, precision), cfg
        if overrides.get("n_resblocks") not in (None, teacher_blocks):
            print(f"[load] --n_resblocks {student_blocks} ignored: the checkpoint has {teacher_blocks} trunk blocks")
        overrides.pop("n_resblocks", None)
        cfg.pop("n_resblocks", None)
    elif distill is not None:
        print("[distill] only implemented for PropVSR checkpoints; loading normally")

    G, cfg = build_from_checkpoint(obj, {**overrides, **{k: cfg[k] for k in ("T", "lr_train_crop") if k in cfg}},
                                   fallbacks)
    print(f"[load] {cfg['name']} | " + ", ".join(f"{k}={v}" for k, v in sorted(cfg.items()) if k != "name"))
    if cfg["name"] == "basicvsrpp":
        # BasicVSR++ runs fp32 weights under autocast (its deformable conv / SPyNet path).
        return G.to(device).eval(), cfg
    return setup_model(G, device, precision), cfg
