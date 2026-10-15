"""Video IO: OpenCV frame reading and an FFmpeg raw-RGB -> UTVideo AVI writer.

cv2 is imported lazily so SISR-only installs don't need opencv
(``pip install nigmo-sr[video]``).
"""
import math
import os
import subprocess

import torch

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def is_video(p):
    return os.path.splitext(p)[1].lower() in VIDEO_EXTS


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


def tensor_to_rgb24_bytes(t: torch.Tensor) -> bytes:
    """Convert one CPU SR tensor to packed RGB24 bytes for an FFmpeg pipe."""
    t = t.clamp(0, 1).detach().cpu()
    if t.dim() == 4:
        t = t[0]
    # Convert to uint8 in torch first so NumPy never has to handle float16.
    u8 = (t.permute(1, 2, 0) * 255.0 + 0.5).to(torch.uint8).contiguous()
    return u8.numpy().tobytes()


def open_ffmpeg_pipe(fps: float, width: int, height: int, out_path: str):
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


# Old name.
open_ffmpeg_utvideo_pipe = open_ffmpeg_pipe
