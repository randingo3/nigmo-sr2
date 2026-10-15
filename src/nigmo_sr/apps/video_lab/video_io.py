"""Load a segment of a video file or image-sequence folder; save clips.

Uses PyAV (``pip install av``) for video files; image folders need only Pillow.
"""
import os
from dataclasses import dataclass
from fractions import Fraction
from typing import List, Optional

from PIL import Image

from ...common.image_io import list_images

VIDEO_TYPES = [("Videos", "*.mp4 *.mkv *.avi *.mov *.m4v *.webm *.mpg *.mpeg *.m2v *.vob *.ts *.wmv"),
               ("All files", "*.*")]


@dataclass
class SourceInfo:
    path: str
    kind: str              # "video" | "frames"
    width: int
    height: int
    fps: float
    frames: int            # 0 if unknown
    first_pts: Optional[int] = None   # timestamp of frame 0 (MPEG-PS / raw .m2v don't start at 0)

    def describe(self) -> str:
        n = f"{self.frames} frames" if self.frames else "unknown length"
        return f"{os.path.basename(self.path)} | {self.width}x{self.height} @ {self.fps:.3g} fps | {n}"


def probe(path: str) -> SourceInfo:
    if os.path.isdir(path):
        files = list_images(path)
        if not files:
            raise ValueError(f"No images in {path}")
        with Image.open(files[0]) as im:
            w, h = im.size
        return SourceInfo(path, "frames", w, h, 25.0, len(files))
    import av
    with av.open(path) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate or s.guessed_rate or 25)
        n = s.frames or (int(float(c.duration / av.time_base) * fps) if c.duration else 0)
        first_pts = next((f.pts for f in c.decode(s)), None)
        return SourceInfo(path, "video", s.codec_context.width, s.codec_context.height, fps, int(n), first_pts)


def _scaled(img: Image.Image, scale: float) -> Image.Image:
    img = img.convert("RGB")
    if scale == 1.0:
        return img
    w, h = img.size
    return img.resize((max(2, round(w * scale)), max(2, round(h * scale))), Image.LANCZOS)


def read_segment(info: SourceInfo, start: int, count: int, scale: float = 1.0) -> List[Image.Image]:
    """``count`` frames from frame index ``start`` (optionally downscaled)."""
    start = max(0, int(start))
    if info.kind == "frames":
        files = list_images(info.path)[start:start + count]
        return [_scaled(Image.open(p), scale) for p in files]
    # Seek a little before the target and decode forward. Seeks in some containers (MPEG-PS)
    # land late, so if the first frame is already past ``start``, retry from further back.
    for back_seconds in (1.0, 10.0, None):
        out = _read_video_segment(info, start, count, scale, back_seconds)
        if out is not None:
            return out
    return []


def _read_video_segment(info: SourceInfo, start: int, count: int, scale: float,
                        back_seconds: Optional[float]) -> Optional[List[Image.Image]]:
    """``None`` if the seek landed after ``start`` (try further back)."""
    import av
    out: List[Image.Image] = []
    with av.open(info.path) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        tb, fps = s.time_base, Fraction(info.fps).limit_denominator(100000)
        pts0 = info.first_pts or 0
        seeked = start > 0 and tb and back_seconds is not None and Fraction(start) / fps > back_seconds
        if seeked:
            target = pts0 + int((Fraction(start) / fps - Fraction(back_seconds)) / tb)
            c.seek(target, stream=s, backward=True, any_frame=False)
        index = None
        for frame in c.decode(s):
            if frame.pts is not None and tb:
                index = int(round(float((frame.pts - pts0) * tb * fps)))
            elif seeked:
                return None  # no timestamps: frames can only be counted from the start
            else:
                index = 0 if index is None else index + 1
            if seeked and index > start and not out:
                return None
            if index < start:
                continue
            out.append(_scaled(frame.to_image(), scale))
            if len(out) >= count:
                break
    return out


def save_frames(frames, folder: str, stem: str = "frame") -> int:
    os.makedirs(folder, exist_ok=True)
    for i, f in enumerate(frames):
        f.save(os.path.join(folder, f"{stem}_{i:05d}.png"))
    return len(frames)


def save_video(frames, path: str, fps: float = 25.0, codec: Optional[str] = None):
    """Lossless by default: FFV1 in .mkv (or UTVideo in .avi)."""
    import av
    ext = os.path.splitext(path)[1].lower()
    codec = codec or ("utvideo" if ext == ".avi" else "ffv1")
    with av.open(path, "w") as c:
        s = c.add_stream(codec, rate=Fraction(fps).limit_denominator(100000))
        s.width, s.height = frames[0].size
        s.pix_fmt = "gbrp" if codec == "utvideo" else "bgr0"
        for f in frames:
            for pkt in s.encode(av.VideoFrame.from_image(f.convert("RGB")).reformat(format=s.pix_fmt)):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)
