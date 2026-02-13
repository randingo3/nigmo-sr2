# vsr_infer_fast.py (updated for PropVSRNet / vsr_model.py)
import os, sys, argparse, shutil, subprocess, math
from collections import deque
from typing import List
import torch
from PIL import Image
import numpy as np
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import contextlib

# UPDATED: import from vsr_model.py
from vsr_model import VSRNet, PropVSRNet, warp_with_flow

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

def _extract_g_state(obj):
    if isinstance(obj, dict):
        for k in ("model", "G", "generator", "state_dict"):
            if isinstance(obj.get(k), dict):
                return obj[k]
        if obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
            return obj
    raise ValueError("Could not find generator weights in the file.")

def load_generator(weights: str, device, scale: int, n_feats: int, n_resblocks: int,
                   align_feats: int, T: int, temporal_mode: str, precision: str):
    print(f"[load] loading generator from: {weights}")

    # UPDATED: choose model class
    if temporal_mode == "propagation":
        G = PropVSRNet(scale=scale, n_feats=n_feats, n_resblocks=n_resblocks, T=T)
    else:
        G = VSRNet(scale=scale, n_feats=n_feats, n_resblocks=n_resblocks,
                   align_feats=align_feats, T=T, temporal_mode=temporal_mode)

    obj = torch.load(weights, map_location="cpu")
    try:
        sd = _extract_g_state(obj)
    except Exception:
        sd = obj

    sd = { (k[7:] if k.startswith("module.") else k): v
           for k, v in sd.items() if isinstance(v, torch.Tensor) }

    inc = G.load_state_dict(sd, strict=False)
    print(f"[load] loaded with strict=False | missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}")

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

def _prop_forward_from_cached(model: PropVSRNet, lr_stack: List[torch.Tensor], feats: List[torch.Tensor]) -> torch.Tensor:
    K = len(lr_stack)
    c = K // 2

    # forward propagation
    h = torch.zeros_like(feats[0])
    h_fwd = []
    for t in range(K):
        if t > 0:
            f = model.flow(lr_stack[t - 1], lr_stack[t])
            h = warp_with_flow(h, f)
        h = model.fuse_fwd(torch.cat([feats[t], h], dim=1))
        h_fwd.append(h)

    # backward propagation
    h = torch.zeros_like(feats[0])
    h_bwd = [None] * K
    for t in range(K - 1, -1, -1):
        if t < K - 1:
            f = model.flow(lr_stack[t + 1], lr_stack[t])
            h = warp_with_flow(h, f)
        h = model.fuse_bwd(torch.cat([feats[t], h], dim=1))
        h_bwd[t] = h

    fused = model.fuse_center(torch.cat([feats[c], h_fwd[c], h_bwd[c]], dim=1))
    out_feat = model.trunk(fused) + fused
    out = model.tail(model.ups(out_feat))
    return out

@torch.inference_mode()
def stream_sequence_SR_fast(model, frames_cpu: List[torch.Tensor], device, T: int, precision: str) -> List[torch.Tensor]:
    """
    frames_cpu: list of [1,3,H,W] CPU tensors (pinned). Returns SR tensors on CPU.
    Uses feature caching: only the new frame's features are computed each step.
    """
    if len(frames_cpu) == 0:
        return []
    r = T // 2

    # mirror pad
    left = [frames_cpu[0] for _ in range(r)]
    right = [frames_cpu[-1] for _ in range(r)]
    seq = left + frames_cpu + right

    out_list: List[torch.Tensor] = []

    # Move first window to GPU
    gpu_frames: deque = deque(maxlen=T)
    feats: deque = deque(maxlen=T)

    for i in range(T):
        x = seq[i].to(device, non_blocking=True).to(memory_format=torch.channels_last)
        gpu_frames.append(x)

    with _autocast_ctx(device, precision):
        for x in list(gpu_frames):
            feats.append(model.feat(x))  # cached feature extraction

    # main loop
    for t in range(len(frames_cpu)):
        with _autocast_ctx(device, precision):
            if isinstance(model, PropVSRNet):
                sr = _prop_forward_from_cached(model, list(gpu_frames), list(feats))
            else:
                sr = _vsr_forward_from_feats(model, list(feats))

        out_list.append(sr.detach().cpu())

        if t < len(frames_cpu) - 1:
            nxt = seq[t + T].to(device, non_blocking=True).to(memory_format=torch.channels_last)
            with _autocast_ctx(device, precision):
                nxt_feat = model.feat(nxt)
            gpu_frames.append(nxt)
            feats.append(nxt_feat)

    return out_list

# ------------------------
# IO / encoding
# ------------------------

def write_video_utvideo_rgb24(frames_dir: str, fps: float, out_path: str):
    cmd = [
        "ffmpeg", "-y",
        "-framerate", f"{fps:.06f}",
        "-i", os.path.join(frames_dir, "%06d.png"),
        "-c:v", "utvideo",
        "-pix_fmt", "rgb24",
        out_path
    ]
    print("[ffmpeg]", " ".join(cmd))
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        print(res.stderr.decode("utf-8"))
        raise RuntimeError("ffmpeg failed to encode UTVideo AVI.")

def process_video(model, device, T, in_path, out_path, tmp_root, max_seq_len=0, precision="fp16"):
    if not check_ffmpeg():
        raise RuntimeError("ffmpeg not found. Please install ffmpeg to write UTVideo .avi.")
    cap, fps, w, h, n = open_video_reader(in_path)
    print(f"[video] {os.path.basename(in_path)} | {w}x{h} | {fps:.3f} fps | {n} frames")

    seg_size = max_seq_len if max_seq_len and max_seq_len > 0 else n
    seg_count = int(math.ceil(n / float(seg_size)))
    seg_paths = []
    global_frame_idx = 0
    start_time = time.time()

    for seg_idx in range(seg_count):
        frames_cpu: List[torch.Tensor] = []
        needed = min(seg_size, n - global_frame_idx)
        for _ in range(needed):
            fr = read_next_frame(cap)
            if fr is None: break
            frames_cpu.append(to_tensor(fr, pin=True))
            global_frame_idx += 1
        if not frames_cpu: break

        sr_frames = stream_sequence_SR_fast(model, frames_cpu, device, T, precision)

        seg_dir = os.path.join(tmp_root, f"seg_{seg_idx:03d}")
        if os.path.isdir(seg_dir):
            shutil.rmtree(seg_dir)
        os.makedirs(seg_dir, exist_ok=True)

        with ThreadPoolExecutor(max_workers=max(1, os.cpu_count() // 2)) as pool:
            futs = []
            for i, sr in enumerate(sr_frames):
                path = os.path.join(seg_dir, f"{i:06d}.png")
                futs.append(pool.submit(lambda im_t, p: tensor_to_image(im_t).save(p), sr, path))
            for f in as_completed(futs):
                f.result()

        seg_out = os.path.join(tmp_root, f"seg_{seg_idx:03d}.avi")
        write_video_utvideo_rgb24(seg_dir, fps, seg_out)
        seg_paths.append(seg_out)

    cap.release()

    if len(seg_paths) == 1:
        shutil.move(seg_paths[0], out_path)
        print(f"[done] wrote {out_path} | total {time.time() - start_time:.2f}s")
        return

    concat_list = os.path.join(tmp_root, "concat.txt")
    with open(concat_list, "w") as f:
        for p in seg_paths:
            f.write(f"file '{os.path.abspath(p)}'\n")
    cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list, "-c", "copy", out_path]
    print("[ffmpeg]", " ".join(cmd))
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        print(res.stderr.decode("utf-8"))
        raise RuntimeError("ffmpeg concat failed.")
    print(f"[done] wrote {out_path}")
    print(f"--- {time.time() - start_time:.2f} seconds ---")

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
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out_img_ext", type=str, default="png", choices=["png","webp"])
    ap.add_argument("--max_seq_len", type=int, default=0, help="Optional: segment size for very long videos")
    ap.add_argument("--precision", type=str, default="fp16", choices=["fp32","fp16","bf16"], help="Inference precision")
    args = ap.parse_args()

    use_cuda = torch.cuda.is_available() and args.device == "cuda"
    device = torch.device("cuda" if use_cuda else "cpu")

    G = load_generator(args.weights, device, args.scale, args.n_feats, args.n_resblocks,
                       args.align_feats, args.T, args.temporal_mode, args.precision)

    lr_root  = args.lr_root
    out_root = ensure_dir(args.out_root)

    entries = [os.path.join(lr_root, f) for f in os.listdir(lr_root)]
    videos = [p for p in entries if os.path.isfile(p) and is_video(p)]
    seqs   = [p for p in entries if os.path.isdir(p) and any(is_image(os.path.join(p, f)) for f in os.listdir(p))]

    tmp_root = ensure_dir(os.path.join(out_root, "_tmp_vsr"))
    for vp in videos:
        base = os.path.splitext(os.path.basename(vp))[0]
        out_path = os.path.join(out_root, f"{base}.avi")
        process_video(G, device, args.T, vp, out_path, tmp_root, args.max_seq_len, args.precision)

    for sp in seqs:
        name = os.path.basename(sp)
        out_seq = os.path.join(out_root, name)
        ensure_dir(out_seq)
        process_image_sequence(G, device, args.T, sp, out_seq, args.out_img_ext, args.precision)

    try:
        shutil.rmtree(tmp_root)
    except Exception:
        pass

    print("[done] Inference complete.")
    

if __name__ == "__main__":
    main()
