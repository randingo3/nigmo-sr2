import os, sys, argparse, shutil, subprocess, math
from collections import deque
from typing import List
import torch
from PIL import Image
import numpy as np
import time

from vsr_model import VSRNet  # make sure this is in your PYTHONPATH / same folder

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
IMG_EXTS   = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

def is_video(p): return os.path.splitext(p)[1].lower() in VIDEO_EXTS
def is_image(p): return os.path.splitext(p)[1].lower() in IMG_EXTS
def ensure_dir(d): os.makedirs(d, exist_ok=True); return d

def list_image_sequence(seq_dir):
    files = [os.path.join(seq_dir, f) for f in os.listdir(seq_dir) if is_image(f)]
    files.sort()
    return files

def to_tensor(img: np.ndarray) -> torch.Tensor:
    # img RGB uint8 HxWxC -> tensor [1,3,H,W] in [0,1]
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    t = torch.from_numpy(img).permute(2,0,1).float() / 255.0
    return t.unsqueeze(0)

def load_image(path: str) -> torch.Tensor:
    im = Image.open(path).convert("RGB")
    arr = np.array(im)  # HWC RGB uint8
    return to_tensor(arr)

def tensor_to_image(t: torch.Tensor) -> Image.Image:
    t = t.clamp(0,1).detach().cpu()
    if t.dim() == 4: t = t[0]
    arr = (t.permute(1,2,0).numpy() * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")

def _extract_g_state(obj):
    if isinstance(obj, dict):
        for k in ("model","G","generator","state_dict"):
            if isinstance(obj.get(k), dict):
                return obj[k]
        # maybe raw state_dict
        if obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
            return obj
    raise ValueError("Could not find generator weights in the file.")

def load_generator(weights: str, device, scale: int, n_feats: int, n_resblocks: int, align_feats: int, T: int, temporal_mode: str):
    print(f"[load] loading generator from: {weights}")
    G = VSRNet(scale=scale, n_feats=n_feats, n_resblocks=n_resblocks,
               align_feats=align_feats, T=T, temporal_mode=temporal_mode).to(device)
    obj = torch.load(weights, map_location="cpu")
    try:
        sd = _extract_g_state(obj)
    except Exception:
        sd = obj
    # strip DDP prefix
    sd = { (k[7:] if k.startswith("module.") else k): v
           for k, v in sd.items() if isinstance(v, torch.Tensor) }
    inc = G.load_state_dict(sd, strict=False)
    print(f"[load] loaded with strict=False | missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}")
    G.eval()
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

@torch.no_grad()
def stream_sequence_SR(model: VSRNet, frames: List[torch.Tensor], device, T: int) -> List[torch.Tensor]:
    """
    frames: list of [1,3,H,W] tensors on CPU. Returns per-frame SR tensors [1,3,Hs,Ws] on CPU.
    Streaming with a rolling window to keep VRAM constant.
    """
    r = T // 2
    from collections import deque
    buf = deque(maxlen=T)
    out_list = []
    if len(frames) == 0:
        return out_list
    left = [frames[0].clone() for _ in range(r)]
    right_pad = [frames[-1].clone() for _ in range(r)]
    seq = left + frames + right_pad

    for t in range(len(frames)):
        if t == 0:
            for i in range(T):
                buf.append(seq[i])
        else:
            buf.append(seq[t + r])
        window = [x.to(device) for x in list(buf)]
        sr = model(window)  # [1,3,Hs,Ws]
        out_list.append(sr.detach().cpu())
    return out_list

def write_video_utvideo_rgb24(frames_dir: str, fps: float, out_path: str):
    """
    Encodes frames at frames_dir/%06d.png into UTVideo RGB24 .avi
    Requires ffmpeg installed in PATH.
    """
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

def process_video(model, device, T, in_path, out_path, tmp_root, max_seq_len=0):
    if not check_ffmpeg():
        raise RuntimeError("ffmpeg not found. Please install ffmpeg to write UTVideo .avi.")
    cap, fps, w, h, n = open_video_reader(in_path)
    print(f"[video] {os.path.basename(in_path)} | {w}x{h} | {fps:.3f} fps | {n} frames")
    seg_size = max_seq_len if max_seq_len and max_seq_len>0 else n
    seg_count = int(math.ceil(n / float(seg_size)))
    seg_paths = []
    global_frame_idx = 0
    start_time = time.time()

    for seg_idx in range(seg_count):
        frames = []
        needed = min(seg_size, n - global_frame_idx)
        for _ in range(needed):
            fr = read_next_frame(cap)
            if fr is None: break
            frames.append(to_tensor(fr))
            global_frame_idx += 1
        if not frames: break

        sr_frames = stream_sequence_SR(model, frames, device, T)

        seg_dir = os.path.join(tmp_root, f"seg_{seg_idx:03d}")
        os.makedirs(seg_dir, exist_ok=True)
        for i, sr in enumerate(sr_frames):
            im = tensor_to_image(sr)
            im.save(os.path.join(seg_dir, f"{i:06d}.png"))

        seg_out = os.path.join(tmp_root, f"seg_{seg_idx:03d}.avi")
        write_video_utvideo_rgb24(seg_dir, fps, seg_out)
        seg_paths.append(seg_out)

    cap.release()

    if len(seg_paths) == 1:
        shutil.move(seg_paths[0], out_path)
        return

    # concat segments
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
    print("--- %s seconds ---" % (time.time() - start_time))

def process_image_sequence(model, device, T, in_seq_dir, out_seq_dir, out_ext):
    paths = list_image_sequence(in_seq_dir)
    if not paths:
        print(f"[warn] no images found in {in_seq_dir}")
        return
    print(f"[seq] {os.path.basename(in_seq_dir)} | {len(paths)} frames")
    r = T // 2
    # mirror pad at ends
    frames = [load_image(paths[0]) for _ in range(r)]
    frames.extend([load_image(p) for p in paths])
    frames.extend([load_image(paths[-1]) for _ in range(r)])
    ensure_dir(out_seq_dir)
    for t in range(r, r + len(paths)):
        start_time = time.time()
        window = [x.to(device) for x in frames[t-r:t+r+1]]
        with torch.no_grad():
            sr = model(window)
        im = tensor_to_image(sr)
        stem = os.path.splitext(os.path.basename(paths[t - r]))[0]
        if out_ext.lower() == "webp":
            im.save(os.path.join(out_seq_dir, f"{stem}.webp"), method=6, quality=100, lossless=True)
        else:
            im.save(os.path.join(out_seq_dir, f"{stem}.png"))
        print("--- %s seconds ---" % (time.time() - start_time))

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
    ap.add_argument("--temporal_mode", type=str, default="offset_attn", choices=["offset_attn","stack_only"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out_img_ext", type=str, default="png", choices=["png","webp"])
    ap.add_argument("--max_seq_len", type=int, default=0, help="Optional: segment size for very long videos")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and args.device=="cuda" else "cpu")
    torch.backends.cudnn.benchmark = True

    G = load_generator(args.weights, device, args.scale, args.n_feats, args.n_resblocks, args.align_feats, args.T, args.temporal_mode)
    G.eval()

    lr_root  = args.lr_root
    out_root = ensure_dir(args.out_root)

    # entries: video files at root, image-seq subfolders
    entries = [os.path.join(lr_root, f) for f in os.listdir(lr_root)]
    videos = [p for p in entries if os.path.isfile(p) and is_video(p)]
    seqs   = [p for p in entries if os.path.isdir(p) and any(is_image(os.path.join(p, f)) for f in os.listdir(p))]

    # videos
    tmp_root = ensure_dir(os.path.join(out_root, "_tmp_vsr"))
    for vp in videos:
        base = os.path.splitext(os.path.basename(vp))[0]
        out_path = os.path.join(out_root, f"{base}.avi")
        process_video(G, device, args.T, vp, out_path, tmp_root, args.max_seq_len)

    # image sequences
    for sp in seqs:
        name = os.path.basename(sp)
        out_seq = os.path.join(out_root, name)
        ensure_dir(out_seq)
        process_image_sequence(G, device, args.T, sp, out_seq, args.out_img_ext)

    # cleanup
    try: shutil.rmtree(tmp_root)
    except Exception: pass

    print("[done] Inference complete.")

if __name__ == "__main__":
    main()
