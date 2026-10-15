"""Random same-crop T-frame LR windows (videos or image sequences) used as
knowledge-distillation inputs."""
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
from PIL import Image

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass
class _Source:
    kind: str
    path: str
    frames: Optional[List[str]] = None
    count: int = 0


class CalibrationSampler:
    """Random same-crop T-frame windows from videos/image sequences in lr_root."""

    def __init__(self, lr_root: str, T: int, crop: int, seed: int = 1234):
        self.lr_root = lr_root
        self.T = T
        self.crop = crop
        self.rng = random.Random(seed)
        self.sources: List[_Source] = []
        self._caps = {}
        self._scan()
        if not self.sources:
            raise RuntimeError(f"No usable video/image-sequence sources found under {lr_root!r}")

    def _scan(self):
        import cv2
        for name in os.listdir(self.lr_root):
            path = os.path.join(self.lr_root, name)
            if os.path.isfile(path) and os.path.splitext(path)[1].lower() in VIDEO_EXTS:
                cap = cv2.VideoCapture(path)
                if cap.isOpened():
                    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    if n >= 1:
                        self.sources.append(_Source("video", path, count=n))
                cap.release()
            elif os.path.isdir(path):
                frames = [
                    os.path.join(path, f) for f in os.listdir(path)
                    if os.path.splitext(f)[1].lower() in IMG_EXTS
                ]
                frames.sort()
                if frames:
                    self.sources.append(_Source("images", path, frames=frames, count=len(frames)))

    def _read_video_window(self, src: _Source) -> Optional[List[np.ndarray]]:
        import cv2
        cap = self._caps.get(src.path)
        if cap is None:
            cap = cv2.VideoCapture(src.path)
            self._caps[src.path] = cap
        if not cap.isOpened():
            return None

        max_start = max(src.count - self.T, 0)
        start = self.rng.randint(0, max_start) if max_start > 0 else 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        frames = []
        for _ in range(self.T):
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not frames:
            return None
        while len(frames) < self.T:
            frames.append(frames[-1].copy())
        return frames

    def _read_image_window(self, src: _Source) -> Optional[List[np.ndarray]]:
        assert src.frames is not None
        max_start = max(len(src.frames) - self.T, 0)
        start = self.rng.randint(0, max_start) if max_start > 0 else 0
        selected = src.frames[start:start + self.T]
        if not selected:
            return None
        while len(selected) < self.T:
            selected.append(selected[-1])
        return [np.array(Image.open(p).convert("RGB"), copy=True) for p in selected]

    def sample(self) -> List[torch.Tensor]:
        # A few retries make this robust to a damaged/seek-hostile source.
        for _ in range(12):
            src = self.rng.choice(self.sources)
            frames = self._read_video_window(src) if src.kind == "video" else self._read_image_window(src)
            if not frames:
                continue
            h, w = frames[0].shape[:2]
            if any(f.shape[:2] != (h, w) for f in frames):
                continue

            ch = min(self.crop, h) if self.crop > 0 else h
            cw = min(self.crop, w) if self.crop > 0 else w
            y = self.rng.randint(0, h - ch) if h > ch else 0
            x = self.rng.randint(0, w - cw) if w > cw else 0

            out = []
            for frame in frames:
                arr = np.ascontiguousarray(frame[y:y + ch, x:x + cw])
                t = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
                out.append(t)
            return out
        raise RuntimeError("Could not sample a valid calibration window")

    def close(self):
        for cap in self._caps.values():
            try:
                cap.release()
            except Exception:
                pass
        self._caps.clear()
