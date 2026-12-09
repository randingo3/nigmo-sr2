"""Device / precision / AMP / torch.compile helpers for training and inference."""
import contextlib
import sys

import torch


def amp_dtype(precision: str, device: torch.device):
    """torch dtype for autocast, or None for fp32 / non-CUDA."""
    if device.type != "cuda":
        return None
    precision = precision.lower()
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    return None


def autocast_ctx(device: torch.device, precision: str):
    """Inference autocast for ``--precision fp32|fp16|bf16``."""
    dtype = amp_dtype(precision, device)
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def train_autocast(enabled: bool):
    """Training autocast (``--amp``); a no-op without CUDA."""
    return torch.autocast(device_type="cuda", enabled=bool(enabled) and torch.cuda.is_available())


def grad_scaler(enabled: bool):
    """GradScaler that works on both old (<2.3) and new PyTorch."""
    enabled = bool(enabled) and torch.cuda.is_available()
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def scaler_step_and_update(scaler, optimizer, scheduler=None) -> bool:
    """Run ``scaler.step(optimizer)`` + ``scaler.update()``, stepping ``scheduler`` only if
    the optimizer actually stepped (no FP16 inf/nan overflow).
    """
    scale_before = scaler.get_scale() if scaler.is_enabled() else None
    scaler.step(optimizer)
    scaler.update()
    stepped = (scale_before is None) or (scaler.get_scale() >= scale_before)
    if scheduler is not None and stepped:
        scheduler.step()
    return stepped


def setup_model(model: torch.nn.Module, device: torch.device, precision: str):
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    model = model.to(device)
    model = model.to(memory_format=torch.channels_last)

    if device.type == "cuda":
        if precision.lower() == "fp16":
            model.half()
        elif precision.lower() == "bf16":
            if torch.cuda.is_bf16_supported():
                model.bfloat16()
            else:
                model.half()
        else:
            model.float()
    else:
        model.float()

    model.eval()
    return model


def maybe_compile_model(model: torch.nn.Module, device: torch.device, mode: str = "off", force: bool = False):
    """Optionally compile the hot PropVSR/VSR submodules.

    On current PyTorch, ``max-autotune`` enables CUDA Graphs by default.
    PropVSR intentionally keeps feature/flow/hidden-state tensors alive across
    repeated calls to separately compiled submodules, which is incompatible
    with CUDA Graph output-storage reuse unless those outputs are cloned.
    ``max-autotune-no-cudagraphs`` keeps the autotuning but avoids that copy/
    lifetime problem and is therefore the recommended mode for this script.

    On native Windows we now probe for an importable Triton installation
    (e.g. triton-windows) instead of unconditionally requiring --compile_force.
    ``--compile_force`` remains available to bypass the probe.
    """
    mode = (mode or "off").lower()
    if mode == "off":
        return model
    if not hasattr(torch, "compile"):
        print("[compile] torch.compile is unavailable in this PyTorch build; continuing eager.")
        return model
    if device.type != "cuda":
        print("[compile] requested, but CUDA is not active; continuing eager.")
        return model

    if sys.platform == "win32" and not force:
        try:
            import triton  # noqa: F401
            print(f"[compile] native Windows Triton detected (version {getattr(triton, '__version__', 'unknown')}).")
        except Exception as e:
            print("[compile] native Windows + CUDA detected, but Triton could not be imported.")
            print(f"[compile] Triton import error: {type(e).__name__}: {e}")
            print("[compile] continuing eager; use --compile_force only if you know your backend is usable.")
            return model

    if mode == "max-autotune" and hasattr(model, "fuse_fwd"):
        print("[compile] WARNING: max-autotune enables CUDA Graphs by default.")
        print("[compile] PropVSR keeps outputs alive across repeated compiled submodule calls,")
        print("[compile] which can trigger 'CUDAGraphs ... overwritten by a subsequent run'.")
        print("[compile] Recommended: --compile_mode max-autotune-no-cudagraphs")

    compile_mode = None if mode == "default" else mode
    names = ["feat", "trunk", "flow", "fuse_fwd", "fuse_bwd", "fuse_center", "post_refine"]
    compiled = []
    try:
        for name in names:
            mod = getattr(model, name, None)
            if mod is None:
                continue
            kwargs = {} if compile_mode is None else {"mode": compile_mode}
            setattr(model, name, torch.compile(mod, **kwargs))
            compiled.append(name)
        print(f"[compile] wrapped: {', '.join(compiled) if compiled else 'no matching submodules'} | mode={mode}")
        print("[compile] first inference at each new shape may be much slower due to compilation.")
    except Exception as e:
        print(f"[compile] setup failed ({type(e).__name__}: {e}); continuing with whatever remained eager.")
    return model
