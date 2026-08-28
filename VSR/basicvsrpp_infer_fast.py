"""Inference for the repo-native BasicVSR++ branch.

BasicVSR++ is sequence-bidirectional, so unlike PropVSR it cannot emit a frame
before seeing future context.  This script supports full-sequence inference or
overlapping chunks to control VRAM.  Video output is piped directly to FFmpeg.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List

import numpy as np
from PIL import Image
import torch

from basicvsrpp_model import BasicVSRPlusPlusRepo, extract_generator_state

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def is_video(p): return os.path.splitext(p)[1].lower() in VIDEO_EXTS

def is_image(p): return os.path.splitext(p)[1].lower() in IMG_EXTS

def ensure_dir(p): os.makedirs(p, exist_ok=True); return p


def to_tensor(arr: np.ndarray) -> torch.Tensor:
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)


def load_image(path: str) -> torch.Tensor:
    return to_tensor(np.array(Image.open(path).convert("RGB"), copy=True))


def tensor_to_image(x: torch.Tensor) -> Image.Image:
    x = x.clamp(0, 1).detach().cpu()
    arr = (x.permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def tensor_to_rgb24_bytes(x: torch.Tensor) -> bytes:
    x = x.clamp(0, 1).detach().cpu()
    arr = (x.permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)
    return arr.tobytes()


def autocast_ctx(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return contextlib.nullcontext()
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def load_model(path: str, device, args):
    obj = torch.load(path, map_location="cpu")
    arch = obj.get("arch", {}) if isinstance(obj, dict) else {}

    def pick(name, cli_value):
        return arch.get(name, cli_value)

    model = BasicVSRPlusPlusRepo(
        scale=int(pick("scale", args.scale)),
        mid_channels=int(pick("mid_channels", args.mid_channels)),
        num_blocks=int(pick("num_blocks", args.num_blocks)),
        feat_blocks=int(pick("feat_blocks", args.feat_blocks)),
        reconstruction_blocks=int(pick("reconstruction_blocks", args.reconstruction_blocks)),
        deform_groups=int(pick("deform_groups", args.deform_groups)),
        max_residue_magnitude=float(pick("max_residue_magnitude", args.max_residue_magnitude)),
        propagation_mode=str(pick("propagation_mode", args.propagation_mode)),
    )
    sd = extract_generator_state(obj)
    inc = model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    print(f"[load] {path} | arch={model.arch_config()} | missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}")
    return model


@torch.inference_mode()
def infer_sequence_chunked(
    model,
    frames_cpu: List[torch.Tensor],
    device,
    *,
    precision: str,
    chunk: int,
    overlap: int,
) -> List[torch.Tensor]:
    n = len(frames_cpu)
    if n < 3:
        raise ValueError("Need at least 3 frames for BasicVSR++ inference")

    def run_window(a: int, b: int) -> torch.Tensor:
        x = torch.stack(frames_cpu[a:b], dim=0).unsqueeze(0).to(device, non_blocking=True)
        with autocast_ctx(device, precision):
            y = model(x).clamp(0, 1)
        return y[0].float().cpu()

    if chunk <= 0 or n <= chunk:
        y = run_window(0, n)
        return [y[i] for i in range(n)]

    if overlap < 0:
        raise ValueError("overlap must be >=0")
    if chunk <= 2 * overlap + 2:
        raise ValueError("chunk must be > 2*overlap+2")

    core = chunk - 2 * overlap
    outputs: List[torch.Tensor | None] = [None] * n
    core_start = 0
    while core_start < n:
        core_end = min(n, core_start + core)
        win_start = max(0, core_start - overlap)
        win_end = min(n, core_end + overlap)
        # Maintain >=3 frames at very short final edge.
        if win_end - win_start < 3:
            win_start = max(0, win_end - 3)
        print(f"[chunk] window {win_start}:{win_end} | keep {core_start}:{core_end}")
        y = run_window(win_start, win_end)
        for g in range(core_start, core_end):
            outputs[g] = y[g - win_start]
        core_start = core_end

    if any(x is None for x in outputs):
        raise RuntimeError("chunk assembly left missing output frames")
    return [x for x in outputs if x is not None]


def open_video_reader(path):
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or math.isnan(fps): fps = 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap, fps, w, h, n


def read_all_video(path: str):
    import cv2
    cap, fps, w, h, n = open_video_reader(path)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frames.append(to_tensor(rgb))
    cap.release()
    return frames, fps, w, h, n


def open_ffmpeg_pipe(fps: float, width: int, height: int, out_path: str):
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s:v", f"{width}x{height}",
        "-framerate", f"{fps:.06f}",
        "-i", "pipe:0", "-an",
        "-c:v", "utvideo",
        out_path,
    ]
    print("[ffmpeg]", " ".join(cmd))
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=None)


def process_video(model, device, in_path, out_path, args):
    frames, fps, w, h, reported_n = read_all_video(in_path)
    print(f"[video] {os.path.basename(in_path)} | {w}x{h} | {fps:.3f} fps | {len(frames)} frames")
    t0 = time.time()
    sr = infer_sequence_chunked(
        model, frames, device,
        precision=args.precision,
        chunk=args.chunk,
        overlap=args.overlap,
    )
    out_w, out_h = w * model.scale, h * model.scale
    ff = open_ffmpeg_pipe(fps, out_w, out_h, out_path)
    try:
        for frame in sr:
            ff.stdin.write(tensor_to_rgb24_bytes(frame))
        ff.stdin.close()
    except BrokenPipeError as e:
        raise RuntimeError("FFmpeg pipe closed unexpectedly") from e
    rc = ff.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg failed with exit code {rc}")
    print(f"[done] {out_path} | {time.time()-t0:.2f}s")


def process_sequence(model, device, in_dir, out_dir, args):
    paths = sorted(os.path.join(in_dir, f) for f in os.listdir(in_dir) if is_image(f))
    if len(paths) < 3:
        print(f"[warn] skipping {in_dir}: need >=3 images")
        return
    frames = [load_image(p) for p in paths]
    print(f"[seq] {os.path.basename(in_dir)} | {len(frames)} frames")
    t0 = time.time()
    sr = infer_sequence_chunked(
        model, frames, device,
        precision=args.precision,
        chunk=args.chunk,
        overlap=args.overlap,
    )
    ensure_dir(out_dir)

    def save_one(frame, path):
        tensor_to_image(frame).save(path)

    with ThreadPoolExecutor(max_workers=max(1, os.cpu_count() // 2)) as pool:
        futs = []
        for src, out in zip(paths, sr):
            stem = os.path.splitext(os.path.basename(src))[0]
            ext = args.out_img_ext
            dst = os.path.join(out_dir, f"{stem}.{ext}")
            futs.append(pool.submit(save_one, out, dst))
        for f in as_completed(futs):
            f.result()
    print(f"[done] {out_dir} | {time.time()-t0:.2f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--lr_root", default="LR")
    ap.add_argument("--out_root", default="results_basicvsrpp")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp16")
    ap.add_argument("--chunk", type=int, default=30, help="0 = full sequence; otherwise overlapping temporal chunk size")
    ap.add_argument("--overlap", type=int, default=6, help="context frames on each side of a chunk core")
    ap.add_argument("--out_img_ext", choices=["png", "webp"], default="png")

    # Used only when loading a checkpoint that lacks an embedded arch dict.
    ap.add_argument("--scale", type=int, default=2, choices=[1, 2, 4])
    ap.add_argument("--mid_channels", type=int, default=64)
    ap.add_argument("--num_blocks", type=int, default=7)
    ap.add_argument("--feat_blocks", type=int, default=5)
    ap.add_argument("--reconstruction_blocks", type=int, default=5)
    ap.add_argument("--deform_groups", type=int, default=16)
    ap.add_argument("--max_residue_magnitude", type=float, default=10.0)
    ap.add_argument(
        "--propagation_mode", choices=["native", "output_quarter"], default="native",
        help="Used only for old checkpoints without embedded architecture metadata",
    )
    args = ap.parse_args()

    use_cuda = torch.cuda.is_available() and args.device == "cuda"
    device = torch.device("cuda" if use_cuda else "cpu")
    if args.precision == "bf16" and use_cuda and not torch.cuda.is_bf16_supported():
        print("[precision] bf16 unsupported; using fp16")
        args.precision = "fp16"

    model = load_model(args.weights, device, args)
    ensure_dir(args.out_root)
    entries = [os.path.join(args.lr_root, f) for f in os.listdir(args.lr_root)]
    videos = [p for p in entries if os.path.isfile(p) and is_video(p)]
    seqs = [p for p in entries if os.path.isdir(p) and any(is_image(os.path.join(p, f)) for f in os.listdir(p))]

    for path in videos:
        stem = os.path.splitext(os.path.basename(path))[0]
        process_video(model, device, path, os.path.join(args.out_root, f"{stem}.avi"), args)
    for path in seqs:
        process_sequence(model, device, path, os.path.join(args.out_root, os.path.basename(path)), args)
    print("[done] BasicVSR++ inference complete")


if __name__ == "__main__":
    main()
