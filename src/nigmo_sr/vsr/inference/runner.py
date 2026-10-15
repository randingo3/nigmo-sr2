"""Run a VSR model over videos and image-sequence folders.

The model-specific part is a *strategy*: how to turn a list of LR frames into
SR frames. Video decoding, FFmpeg piping and frame saving are shared.

* ``SlidingStrategy``  - VSRNet / PropVSR, streaming windows with feature cache;
  carries the causal refiner state across ``max_seq_len`` segments.
* ``ChunkedStrategy``  - BasicVSR++, whole-clip recurrent inference in
  overlapping temporal chunks.
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List

import torch

from ...common.image_io import list_images, load_image, tensor_to_image
from ...common.video_io import check_ffmpeg, open_ffmpeg_pipe, open_video_reader, read_next_frame, tensor_to_rgb24_bytes
from ..archs.propvsr import PropVSRNet
from .chunked import infer_sequence_chunked
from .sliding import stream_sequence_SR_fast


def _frame_tensor(rgb, pin=True) -> torch.Tensor:
    t = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).contiguous()
    if pin and torch.cuda.is_available():
        t = t.pin_memory()
    return t


@dataclass
class SlidingStrategy:
    T: int = 5
    precision: str = "fp16"
    min_frames: int = 1

    def reset(self):
        self._state = None
        self._prev_lr = None

    def __call__(self, model, frames: List[torch.Tensor], device) -> List[torch.Tensor]:
        if isinstance(model, PropVSRNet) and getattr(model, "causal_post", False):
            out, self._state = stream_sequence_SR_fast(
                model, frames, device, self.T, self.precision,
                initial_post_state=getattr(self, "_state", None),
                initial_prev_lr_cpu=getattr(self, "_prev_lr", None),
                return_post_state=True,
            )
            self._prev_lr = frames[-1]
            return out
        return stream_sequence_SR_fast(model, frames, device, self.T, self.precision)


@dataclass
class ChunkedStrategy:
    chunk: int = 30
    overlap: int = 6
    precision: str = "fp16"
    min_frames: int = 3

    def reset(self):
        pass

    def __call__(self, model, frames: List[torch.Tensor], device) -> List[torch.Tensor]:
        frames = [f[0] if f.dim() == 4 else f for f in frames]
        return infer_sequence_chunked(model, frames, device, precision=self.precision,
                                      chunk=self.chunk, overlap=self.overlap)


def process_video(model, device, in_path, out_path, strategy, max_seq_len=0):
    if not check_ffmpeg():
        raise RuntimeError("ffmpeg not found. Please install ffmpeg to write UTVideo .avi.")
    cap, fps, w, h, n = open_video_reader(in_path)
    print(f"[video] {os.path.basename(in_path)} | {w}x{h} | {fps:.3f} fps | {n} frames")

    scale = int(getattr(model, "scale", 1))
    ff = open_ffmpeg_pipe(fps, w * scale, h * scale, out_path)

    seg_size = max_seq_len if max_seq_len and max_seq_len > 0 else n
    if seg_size <= 0:
        seg_size = 1 << 30  # tolerate containers that report unknown frame_count
    total = 0
    start_time = time.time()
    strategy.reset()
    try:
        while True:
            frames_cpu: List[torch.Tensor] = []
            for _ in range(seg_size):
                fr = read_next_frame(cap)
                if fr is None:
                    break
                frames_cpu.append(_frame_tensor(fr))
            if not frames_cpu:
                break
            total += len(frames_cpu)
            for sr in strategy(model, frames_cpu, device):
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
    print(f"[done] wrote {out_path} | {total} frames | total {time.time() - start_time:.2f}s")


def _save_frame(sr_tensor, path, ext):
    im = tensor_to_image(sr_tensor)
    if ext.lower() == "webp":
        im.save(path, method=6, quality=100, lossless=True)
    else:
        im.save(path)


def process_image_sequence(model, device, in_seq_dir, out_seq_dir, strategy, out_ext="png"):
    paths = list_images(in_seq_dir)
    if len(paths) < max(1, strategy.min_frames):
        print(f"[warn] skipping {in_seq_dir}: need >= {max(1, strategy.min_frames)} images")
        return
    print(f"[seq] {os.path.basename(in_seq_dir)} | {len(paths)} frames")

    start_time = time.time()
    strategy.reset()
    frames_cpu = [load_image(p, batch_dim=True, pin=True) for p in paths]
    sr_frames = strategy(model, frames_cpu, device)
    print(f"--- {time.time() - start_time:.3f} seconds ---")

    os.makedirs(out_seq_dir, exist_ok=True)
    with ThreadPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) // 2)) as pool:
        futs = []
        for p, sr in zip(paths, sr_frames):
            stem = os.path.splitext(os.path.basename(p))[0]
            futs.append(pool.submit(_save_frame, sr, os.path.join(out_seq_dir, f"{stem}.{out_ext}"), out_ext))
        for f in as_completed(futs):
            f.result()
