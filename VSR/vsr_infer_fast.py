# vsr_infer_fast.py (updated for PropVSRNet / vsr_model.py)
import os, sys, argparse, subprocess, math
from collections import deque
from typing import List
import torch
from PIL import Image
import numpy as np
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import contextlib

# UPDATED: import from vsr_model.py
from vsr_model import VSRNet, PropVSRNet, warp_with_flow, make_base_grid
from distill import infer_trunk_depth, distill_propvsr

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
IMG_EXTS   = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

def is_video(p): return os.path.splitext(p)[1].lower() in VIDEO_EXTS
def is_image(p): return os.path.splitext(p)[1].lower() in IMG_EXTS
def ensure_dir(d): os.makedirs(d, exist_ok=True); return d

def list_image_sequence(seq_dir):
    files = [os.path.join(seq_dir, f) for f in os.listdir(seq_dir) if is_image(f)]
    files.sort()
    return files

def _amp_dtype(precision: str, device: torch.device):
    if device.type != "cuda":
        return None
    precision = precision.lower()
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    return None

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

    if mode == "max-autotune" and isinstance(model, PropVSRNet):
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

def to_tensor(img: np.ndarray, pin: bool = True) -> torch.Tensor:
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    t = t.unsqueeze(0).contiguous()
    if pin and torch.cuda.is_available():
        t = t.pin_memory()
    return t

def load_image(path: str, pin: bool = True) -> torch.Tensor:
    im = Image.open(path).convert("RGB")
    arr = np.array(im, copy=True)
    return to_tensor(arr, pin=pin)

def tensor_to_image(t: torch.Tensor) -> Image.Image:
    t = t.clamp(0, 1).detach().cpu()
    if t.dim() == 4: t = t[0]
    arr = (t.permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")

def tensor_to_rgb24_bytes(t: torch.Tensor) -> bytes:
    """Convert one CPU SR tensor to packed RGB24 bytes for an FFmpeg pipe."""
    t = t.clamp(0, 1).detach().cpu()
    if t.dim() == 4:
        t = t[0]
    # Convert to uint8 in torch first so NumPy never has to handle float16.
    u8 = (t.permute(1, 2, 0) * 255.0 + 0.5).to(torch.uint8).contiguous()
    return u8.numpy().tobytes()

def _extract_g_state(obj):
    if isinstance(obj, dict):
        for k in ("model", "G", "generator", "state_dict"):
            if isinstance(obj.get(k), dict):
                return obj[k]
        if obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
            return obj
    raise ValueError("Could not find generator weights in the file.")

def load_generator(weights: str, device, scale: int, n_feats: int, n_resblocks: int,
                   align_feats: int, T: int, temporal_mode: str, precision: str,
                   lr_root: str = "LR", distill: bool = False, distill_steps: int = 100,
                   distill_root: str = "",
                   distill_crop: int = 64, distill_lr: float = 2e-5,
                   distill_out: str = "", distill_rebuild: bool = False,
                   distill_seed: int = 1234, causal_post: bool = False,
                   causal_post_blocks: int = 3):
    print(f"[load] loading generator from: {weights}")

    obj = torch.load(weights, map_location="cpu")
    try:
        sd = _extract_g_state(obj)
    except Exception:
        sd = obj

    sd = { (k[7:] if k.startswith("module.") else k): v
           for k, v in sd.items() if isinstance(v, torch.Tensor) }

    ckpt_has_causal_post = any(k.startswith("post_refine.") for k in sd)
    if causal_post and not ckpt_has_causal_post:
        print("[causal-post] checkpoint has no post_refine weights; zero-init identity refiner will be used.")
    elif ckpt_has_causal_post and not causal_post:
        print("[causal-post] WARNING: checkpoint contains post_refine weights but --causal_post is off; they will be ignored.")

    if temporal_mode == "propagation":
        teacher_blocks = infer_trunk_depth(sd)
        if teacher_blocks:
            print(f"[load] checkpoint PropVSR trunk depth: {teacher_blocks} blocks")

        if distill and teacher_blocks > n_resblocks:
            print(
                f"[distill] requested student depth {n_resblocks} < checkpoint depth {teacher_blocks}; "
                "preparing distilled student before inference"
            )
            G, cache_path, ran_kd = distill_propvsr(
                teacher_state=sd,
                source_weights=weights,
                lr_root=(distill_root or lr_root),
                scale=scale,
                n_feats=n_feats,
                teacher_blocks=teacher_blocks,
                student_blocks=n_resblocks,
                T=T,
                device=device,
                steps=max(0, distill_steps),
                crop=max(0, distill_crop),
                lr=distill_lr,
                out_path=(distill_out or None),
                rebuild=distill_rebuild,
                seed=distill_seed,
                causal_post=causal_post,
                causal_post_blocks=causal_post_blocks,
            )
            print(
                f"[distill] {'KD completed' if ran_kd else 'student cache loaded'} | "
                f"student={n_resblocks} blocks | {cache_path}"
            )
        else:
            if distill and teacher_blocks and n_resblocks >= teacher_blocks:
                print(
                    f"[distill] skipped: requested {n_resblocks} blocks is not smaller "
                    f"than checkpoint's {teacher_blocks}"
                )
            G = PropVSRNet(
                scale=scale, n_feats=n_feats, n_resblocks=n_resblocks, T=T,
                causal_post=causal_post, causal_post_blocks=causal_post_blocks
            )
            inc = G.load_state_dict(sd, strict=False)
            print(
                f"[load] loaded with strict=False | missing={len(inc.missing_keys)} "
                f"unexpected={len(inc.unexpected_keys)}"
            )
    else:
        if distill:
            print("[distill] currently implemented for --temporal_mode propagation only; loading normally")
        G = VSRNet(scale=scale, n_feats=n_feats, n_resblocks=n_resblocks,
                   align_feats=align_feats, T=T, temporal_mode=temporal_mode)
        inc = G.load_state_dict(sd, strict=False)
        print(
            f"[load] loaded with strict=False | missing={len(inc.missing_keys)} "
            f"unexpected={len(inc.unexpected_keys)}"
        )

    G = setup_model(G, device, precision)
    return G

def check_ffmpeg():
    try:
        out = subprocess.run(["ffmpeg","-version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        return out.returncode == 0
    except FileNotFoundError:
        return False

def open_video_reader(path):
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or math.isnan(fps): fps = 25.0
    w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap, fps, w, h, n

def read_next_frame(cap):
    import cv2
    ok, frame_bgr = cap.read()
    if not ok:
        return None
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return frame_rgb

def _autocast_ctx(device: torch.device, precision: str):
    amp_dtype = _amp_dtype(precision, device)
    if amp_dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=amp_dtype)

# ------------------------
# Cached forward functions
# ------------------------

def _vsr_forward_from_feats(model: VSRNet, feats: List[torch.Tensor]) -> torch.Tensor:
    K = len(feats)
    c = K // 2
    ref = feats[c]

    if getattr(model, "temporal_mode", "offset_attn") == "offset_attn" and model.align is not None and model.fuse is not None:
        aligned = []
        for i, f in enumerate(feats):
            if i == c:
                aligned.append(f)
            else:
                w, _ = model.align(f, ref)
                aligned.append(w)
        fused, _ = model.fuse(aligned, ref)
    else:
        # NOTE: model's stack_only path is untrained/random in vsr_model.py; avoid it for inference.
        fused = ref

    h = model.trunk(fused) + fused
    out = model.tail(model.ups(h))
    return out

def _prop_forward_from_cached(model: PropVSRNet, feats: List[torch.Tensor],
                              fwd_flows: List[torch.Tensor], bwd_flows: List[torch.Tensor],
                              base_grid: torch.Tensor, prev_post_feat=None,
                              post_flow=None):
    """PropVSR center reconstruction using cached features/flows/grid.

    Returns ``(sr, post_state)``. ``post_state`` is the refined reconstruction
    feature used by the optional causal post-trunk recurrence; otherwise None.
    """
    K = len(feats)
    c = K // 2
    if len(fwd_flows) != K - 1 or len(bwd_flows) != K - 1:
        raise ValueError("flow cache must contain K-1 adjacent flow pairs")

    # Forward propagation: 0 -> ... -> center only.
    h = torch.zeros_like(feats[0])
    for t in range(c + 1):
        if t > 0:
            h = warp_with_flow(h, fwd_flows[t - 1], base_grid)
        h = model.fuse_fwd(torch.cat([feats[t], h], dim=1))
    h_fwd_c = h

    # Backward propagation: K-1 -> ... -> center only.
    h = torch.zeros_like(feats[0])
    for t in range(K - 1, c - 1, -1):
        if t < K - 1:
            h = warp_with_flow(h, bwd_flows[t], base_grid)
        h = model.fuse_bwd(torch.cat([feats[t], h], dim=1))
    h_bwd_c = h

    fused = model.fuse_center(torch.cat([feats[c], h_fwd_c, h_bwd_c], dim=1))
    out_feat = model.trunk(fused) + fused
    recon_feat = model.ups(out_feat)

    post_state = None
    if getattr(model, "causal_post", False):
        refined_feat, _ = model.apply_causal_post(
            recon_feat,
            prev_post_feat=prev_post_feat,
            flow_prev_to_cur=post_flow,
        )
        post_state = refined_feat
    else:
        refined_feat = recon_feat

    return model.tail(refined_feat), post_state

@torch.inference_mode()
def stream_sequence_SR_fast(model, frames_cpu: List[torch.Tensor], device, T: int, precision: str,
                            initial_post_state=None, initial_prev_lr_cpu=None,
                            return_post_state: bool = False):
    """
    Fast sliding-window inference with feature/flow/grid caching.

    When ``model.causal_post`` is enabled, the refined post-trunk feature is
    carried frame-to-frame.  ``initial_post_state`` and ``initial_prev_lr_cpu``
    allow that state to continue cleanly across ``--max_seq_len`` video chunks.
    """
    if len(frames_cpu) == 0:
        return ([], initial_post_state) if return_post_state else []
    if T % 2 != 1:
        raise ValueError("T must be odd")
    r = T // 2

    left = [frames_cpu[0] for _ in range(r)]
    right = [frames_cpu[-1] for _ in range(r)]
    seq = left + frames_cpu + right

    out_list: List[torch.Tensor] = []
    gpu_frames: deque = deque(maxlen=T)
    feats: deque = deque(maxlen=T)

    for i in range(T):
        x = seq[i].to(device, non_blocking=True).to(memory_format=torch.channels_last)
        gpu_frames.append(x)

    is_prop = isinstance(model, PropVSRNet)
    is_causal_post = is_prop and getattr(model, "causal_post", False)
    fwd_flows: deque = deque(maxlen=max(T - 1, 1))
    bwd_flows: deque = deque(maxlen=max(T - 1, 1))
    base_grid = None
    post_state = initial_post_state
    external_prev_lr_gpu = None

    if is_causal_post and post_state is not None and initial_prev_lr_cpu is not None:
        external_prev_lr_gpu = initial_prev_lr_cpu.to(device, non_blocking=True).to(memory_format=torch.channels_last)

    with _autocast_ctx(device, precision):
        for x in list(gpu_frames):
            feats.append(model.feat(x))

        if is_prop:
            base_grid = make_base_grid(feats[0])
            gf = list(gpu_frames)
            for i in range(T - 1):
                fwd_flows.append(model.flow(gf[i], gf[i + 1]))
                bwd_flows.append(model.flow(gf[i + 1], gf[i]))

    for t in range(len(frames_cpu)):
        with _autocast_ctx(device, precision):
            if is_prop:
                post_flow = None
                if is_causal_post and post_state is not None:
                    if t == 0 and external_prev_lr_gpu is not None:
                        post_flow = model.flow(external_prev_lr_gpu, list(gpu_frames)[r])
                    else:
                        # Pair (c-1 -> c) is previous output center -> current center.
                        post_flow = list(fwd_flows)[r - 1]

                sr, new_post_state = _prop_forward_from_cached(
                    model, list(feats), list(fwd_flows), list(bwd_flows), base_grid,
                    prev_post_feat=post_state, post_flow=post_flow,
                )
                if is_causal_post:
                    post_state = new_post_state
            else:
                sr = _vsr_forward_from_feats(model, list(feats))

        out_list.append(sr.detach().cpu())

        if t < len(frames_cpu) - 1:
            nxt = seq[t + T].to(device, non_blocking=True).to(memory_format=torch.channels_last)
            old_last = gpu_frames[-1]
            with _autocast_ctx(device, precision):
                nxt_feat = model.feat(nxt)
                if is_prop:
                    fwd_new = model.flow(old_last, nxt)
                    bwd_new = model.flow(nxt, old_last)

            gpu_frames.append(nxt)
            feats.append(nxt_feat)
            if is_prop:
                fwd_flows.append(fwd_new)
                bwd_flows.append(bwd_new)

    return (out_list, post_state) if return_post_state else out_list

# ------------------------
# IO / encoding
# ------------------------

def open_ffmpeg_utvideo_pipe(fps: float, width: int, height: int, out_path: str):
    """Open FFmpeg accepting raw RGB24 frames on stdin and writing UTVideo."""
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s:v", f"{width}x{height}",
        "-framerate", f"{fps:.06f}",
        "-i", "pipe:0",
        "-an",
        "-c:v", "utvideo",
        "-pix_fmt", "rgb24",
        out_path,
    ]
    print("[ffmpeg]", " ".join(cmd))
    # Inherit stderr so FFmpeg can continuously drain diagnostics without a
    # PIPE-buffer deadlock on long videos.
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=None)


def process_video(model, device, T, in_path, out_path, max_seq_len=0, precision="fp16"):
    if not check_ffmpeg():
        raise RuntimeError("ffmpeg not found. Please install ffmpeg to write UTVideo .avi.")
    cap, fps, w, h, n = open_video_reader(in_path)
    print(f"[video] {os.path.basename(in_path)} | {w}x{h} | {fps:.3f} fps | {n} frames")

    scale = int(getattr(model, "scale", 1))
    out_w, out_h = w * scale, h * scale
    ff = open_ffmpeg_utvideo_pipe(fps, out_w, out_h, out_path)

    seg_size = max_seq_len if max_seq_len and max_seq_len > 0 else n
    if seg_size <= 0:
        seg_size = 1 << 30  # tolerate containers that report unknown frame_count
    global_frame_idx = 0
    start_time = time.time()
    post_state = None
    prev_lr_cpu = None

    try:
        while True:
            frames_cpu: List[torch.Tensor] = []
            for _ in range(seg_size):
                fr = read_next_frame(cap)
                if fr is None:
                    break
                frames_cpu.append(to_tensor(fr, pin=True))
                global_frame_idx += 1

            if not frames_cpu:
                break

            if isinstance(model, PropVSRNet) and getattr(model, "causal_post", False):
                sr_frames, post_state = stream_sequence_SR_fast(
                    model, frames_cpu, device, T, precision,
                    initial_post_state=post_state,
                    initial_prev_lr_cpu=prev_lr_cpu,
                    return_post_state=True,
                )
                prev_lr_cpu = frames_cpu[-1]
            else:
                sr_frames = stream_sequence_SR_fast(model, frames_cpu, device, T, precision)
            for sr in sr_frames:
                try:
                    ff.stdin.write(tensor_to_rgb24_bytes(sr))
                except BrokenPipeError as e:
                    raise RuntimeError("ffmpeg pipe closed while writing raw RGB frames") from e

            if len(frames_cpu) < seg_size:
                break
    finally:
        cap.release()
        if ff.stdin is not None:
            try:
                ff.stdin.close()
            except Exception:
                pass

    rc = ff.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {rc}")

    print(f"[done] wrote {out_path} | {global_frame_idx} frames | total {time.time() - start_time:.2f}s")

@torch.inference_mode()
def process_image_sequence(model, device, T, in_seq_dir, out_seq_dir, out_ext, precision="fp16"):
    paths = list_image_sequence(in_seq_dir)
    if not paths:
        print(f"[warn] no images found in {in_seq_dir}")
        return
    print(f"[seq] {os.path.basename(in_seq_dir)} | {len(paths)} frames")

    start_time = time.time()
    frames_cpu = [load_image(p, pin=True) for p in paths]
    sr_frames = stream_sequence_SR_fast(model, frames_cpu, device, T, precision)
    print("--- %s seconds ---" % (time.time() - start_time))

    ensure_dir(out_seq_dir)

    def _save_one(sr_tensor, stem, ext):
        im = tensor_to_image(sr_tensor)
        if ext.lower() == "webp":
            im.save(os.path.join(out_seq_dir, f"{stem}.webp"), method=6, quality=100, lossless=True)
        else:
            im.save(os.path.join(out_seq_dir, f"{stem}.png"))

    with ThreadPoolExecutor(max_workers=max(1, os.cpu_count() // 2)) as pool:
        futs = []
        for p, sr in zip(paths, sr_frames):
            stem = os.path.splitext(os.path.basename(p))[0]
            futs.append(pool.submit(_save_one, sr, stem, out_ext))
        for f in as_completed(futs):
            f.result()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr_root", type=str, default="LR", help="Input LR root folder")
    ap.add_argument("--out_root", type=str, default="results", help="Output folder")
    ap.add_argument("--weights", type=str, required=True, help="Path to generator weights (G_final.pt or checkpoint)")
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--T", type=int, default=5)
    ap.add_argument("--n_feats", type=int, default=64)
    ap.add_argument("--n_resblocks", type=int, default=115, help="Match your training setup")
    ap.add_argument("--align_feats", type=int, default=64)
    ap.add_argument("--temporal_mode", type=str, default="propagation",
                    choices=["offset_attn", "stack_only", "propagation"])
    ap.add_argument("--causal_post", action="store_true",
                    help="Enable causal recurrent post-trunk temporal refinement (PropVSR only)")
    ap.add_argument("--causal_post_blocks", type=int, default=3,
                    help="Residual blocks in the causal post-trunk refiner")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out_img_ext", type=str, default="png", choices=["png","webp"])
    ap.add_argument("--max_seq_len", type=int, default=0, help="Optional: segment size for very long videos")
    ap.add_argument("--precision", type=str, default="fp16", choices=["fp32","fp16","bf16"], help="Inference precision")
    ap.add_argument("--distill", action="store_true",
                    help="If checkpoint has more PropVSR trunk blocks than --n_resblocks, build/cache a depth-remapped student and KD-calibrate it on LR input before inference")
    ap.add_argument("--distill_steps", type=int, default=100,
                    help="Teacher-only KD steps on random LR crops; 0 = intelligent depth-remap initialization only")
    ap.add_argument("--distill_root", type=str, default="",
                    help="Optional representative LR dataset for KD; defaults to --lr_root")
    ap.add_argument("--distill_crop", type=int, default=64,
                    help="LR crop size used for KD calibration (0 = full frame; not recommended for deep models)")
    ap.add_argument("--distill_lr", type=float, default=2e-5,
                    help="Learning rate for student trunk during KD calibration")
    ap.add_argument("--distill_out", type=str, default="",
                    help="Optional student checkpoint path; default is <teacher>.distill<N>.pt")
    ap.add_argument("--distill_rebuild", action="store_true",
                    help="Ignore an existing matching distilled-student cache and rebuild it")
    ap.add_argument("--distill_seed", type=int, default=1234,
                    help="Random seed for LR-window/crop sampling during KD")
    ap.add_argument("--compile_mode", type=str, default="off",
                    choices=["off", "default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
                    help="torch.compile mode; max-autotune-no-cudagraphs is recommended for PropVSR")
    ap.add_argument("--compile_force", action="store_true",
                    help="Attempt torch.compile even on native Windows CUDA")
    args = ap.parse_args()

    if args.causal_post and args.temporal_mode != "propagation":
        ap.error("--causal_post is currently supported only with --temporal_mode propagation.")
    if args.causal_post_blocks < 0:
        ap.error("--causal_post_blocks must be >= 0.")
    if args.causal_post and args.T < 3:
        ap.error("--causal_post requires --T >= 3 so a previous center frame is available.")

    use_cuda = torch.cuda.is_available() and args.device == "cuda"
    device = torch.device("cuda" if use_cuda else "cpu")

    lr_root = args.lr_root
    G = load_generator(
        args.weights, device, args.scale, args.n_feats, args.n_resblocks,
        args.align_feats, args.T, args.temporal_mode, args.precision,
        lr_root=lr_root, distill=args.distill, distill_steps=args.distill_steps,
        distill_root=args.distill_root,
        distill_crop=args.distill_crop, distill_lr=args.distill_lr,
        distill_out=args.distill_out, distill_rebuild=args.distill_rebuild,
        distill_seed=args.distill_seed,
        causal_post=args.causal_post, causal_post_blocks=args.causal_post_blocks,
    )
    G = maybe_compile_model(G, device, args.compile_mode, args.compile_force)

    out_root = ensure_dir(args.out_root)

    entries = [os.path.join(lr_root, f) for f in os.listdir(lr_root)]
    videos = [p for p in entries if os.path.isfile(p) and is_video(p)]
    seqs   = [p for p in entries if os.path.isdir(p) and any(is_image(os.path.join(p, f)) for f in os.listdir(p))]

    for vp in videos:
        base = os.path.splitext(os.path.basename(vp))[0]
        out_path = os.path.join(out_root, f"{base}.avi")
        process_video(G, device, args.T, vp, out_path, args.max_seq_len, args.precision)

    for sp in seqs:
        name = os.path.basename(sp)
        out_seq = os.path.join(out_root, name)
        ensure_dir(out_seq)
        process_image_sequence(G, device, args.T, sp, out_seq, args.out_img_ext, args.precision)

    print("[done] Inference complete.")
    

if __name__ == "__main__":
    main()
