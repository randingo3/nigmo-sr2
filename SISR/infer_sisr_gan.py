# infer_sisr_gan.py (optimized)
import os, glob, time
from typing import List, Tuple, Dict
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor, as_completed

from sisr_model import EDSRLite  # your generator

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

def list_images(d: str) -> List[str]:
    return sorted([p for p in glob.glob(os.path.join(d, "*")) if p.lower().endswith(EXTS)])

def load_image(path: str) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    arr = np.array(img, dtype=np.uint8)
    t = torch.from_numpy(arr).permute(2,0,1).contiguous().float() / 255.0  # CHW, [0,1]
    return t

def save_image(t: torch.Tensor, path: str, ext: str, webp_quality=95, jpg_quality=95, png_compress_level=1):
    t = (t.clamp(0,1) * 255.0).round().byte().cpu().numpy()
    arr = np.transpose(t, (1,2,0))  # HWC
    im = Image.fromarray(arr)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if ext == ".webp":
        im.save(path, format="WEBP", quality=webp_quality, method=6)
    elif ext in (".jpg", ".jpeg"):
        im.save(path, format="JPEG", quality=jpg_quality, optimize=False)
    elif ext == ".png":
        im.save(path, format="PNG", compress_level=png_compress_level, optimize=False)
    else:
        im.save(path)

def _strip_prefix(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if any(k.startswith("module.") for k in sd.keys()):
        sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    return sd

def infer_arch_from_state(sd: Dict[str, torch.Tensor]) -> Tuple[int,int,int]:
    # try to normalize keys first
    sd = dict(sd)
    # head
    head_w = None
    for k in ("head.weight", "model.head.weight"):
        if k in sd: head_w = sd[k]; break
    if head_w is None:
        # strip any prefix up to 'head.weight'
        for k in list(sd.keys()):
            if k.endswith("head.weight"):
                pref = k.split("head.weight")[0]
                sd = {kk.replace(pref, "", 1): vv for kk, vv in sd.items()}
                head_w = sd["head.weight"]
                break
    n_feats = head_w.shape[0]
    # resblocks
    body_ids = set()
    for k in sd.keys():
        if k.startswith("body."):
            try: body_ids.add(int(k.split(".")[1]))
            except: pass
    n_resblocks = (max(body_ids) + 1) if body_ids else 0
    # scale (how many convs in Upsampler)
    tail_convs = [k for k in sd.keys() if k.startswith("tail.0.") and k.endswith(".weight")]
    scale = 4 if len(set(int(k.split(".")[2]) for k in tail_convs)) >= 2 else 2
    k = int(head_w.shape[-1])
    return scale, n_feats, n_resblocks, k

def load_generator(ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and "G" in ckpt:    # full GAN ckpt
        sd = ckpt["G"]
    elif isinstance(ckpt, dict) and "model" in ckpt:  # model-only bundle
        sd = ckpt["model"]
    else:  # raw state_dict
        sd = ckpt
    sd = _strip_prefix(sd)
    scale, n_feats, n_resblocks, k = infer_arch_from_state(sd)
    G = EDSRLite(scale=scale, n_feats=n_feats, n_resblocks=n_resblocks, k=k).to(device)
    G.load_state_dict(sd, strict=True)
    G.eval()
    print(f"Loaded G | scale x{scale}, feats {n_feats}, resblocks {n_resblocks}")
    return G, scale

@torch.no_grad()
def forward_whole(G, batch: torch.Tensor, device: str, use_amp: bool, channels_last: bool):
    # batch: BxCxHxW
    batch = batch.to(device, non_blocking=True)
    if channels_last:
        batch = batch.to(memory_format=torch.channels_last)
    autocast = torch.cuda.amp.autocast(enabled=(use_amp and device.startswith("cuda")))
    with autocast:
        out = G(batch)
    return out.float().clamp_(0,1)

@torch.no_grad()
def forward_tiled_batched(G, img: torch.Tensor, device: str, scale: int,
                          tile: int, pad: int, tile_batch: int,
                          use_amp: bool, channels_last: bool):
    # img: CHW [0,1] on CPU
    C, H, W = img.shape
    tile = min(tile, H, W)
    # Pad once (reflect), constant-size patches thereafter
    img_pad = F.pad(img.unsqueeze(0), (pad, pad, pad, pad), mode='reflect')  # 1xC x (H+2p) x (W+2p)
    # coordinates (ensure last tile hits the edge)
    ys = list(range(0, H - tile, tile)) + [H - tile]
    xs = list(range(0, W - tile, tile)) + [W - tile]
    patches = []
    coords = []
    for y in ys:
        for x in xs:
            # Extract constant-size LR patch with pad around it
            patch = img_pad[:, :, y:y+tile+2*pad, x:x+tile+2*pad]
            patches.append(patch)
            coords.append((y, x))
    sr = torch.zeros(C, H*scale, W*scale, device=device, dtype=torch.float32)
    # process in batches
    for i in range(0, len(patches), tile_batch):
        batch = torch.cat(patches[i:i+tile_batch], dim=0)  # BxCx(tile+2p)x(tile+2p)
        if channels_last:
            batch = batch.to(memory_format=torch.channels_last)
        batch = batch.to(device, non_blocking=True)
        autocast = torch.cuda.amp.autocast(enabled=(use_amp and device.startswith("cuda")))
        with autocast:
            sr_batch = G(batch)  # BxCx((tile+2p)*s)x((tile+2p)*s)
        sr_batch = sr_batch.float()
        # place cores
        for j, (y, x) in enumerate(coords[i:i+tile_batch]):
            core = sr_batch[j, :, pad*scale:pad*scale+tile*scale, pad*scale:pad*scale+tile*scale]
            dy0, dy1 = y*scale, (y+tile)*scale
            dx0, dx1 = x*scale, (x+tile)*scale
            sr[:, dy0:dy1, dx0:dx1].copy_(core)
    return sr.clamp_(0,1)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr_dir", type=str, default="LR")
    ap.add_argument("--out_dir", type=str, default="results")
    ap.add_argument("--ckpt", type=str, default="models/dbpromoimages-v3-27k_GD.pt")
    ap.add_argument("--batch", type=int, default=1, help="images per forward (same HxW required)")
    ap.add_argument("--tile", type=int, default=0, help="LR tile size (0 = whole image)")
    ap.add_argument("--tile_pad", type=int, default=16, help="LR overlap/padding around each tile")
    ap.add_argument("--tile_batch", type=int, default=16, help="tiles per forward when tiling")
    ap.add_argument("--channels_last", action="store_true", help="NHWC for faster convs on Ampere")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model (PyTorch 2.x)")
    ap.add_argument("--fp32", action="store_true", help="disable AMP (use fp32)")
    ap.add_argument("--async_save", action="store_true", help="save images in a background thread")
    ap.add_argument("--out_ext", type=str, default="png", choices=["png","webp","jpg","jpeg"])
    ap.add_argument("--webp_quality", type=int, default=95)
    ap.add_argument("--jpg_quality", type=int, default=95)
    ap.add_argument("--png_compress_level", type=int, default=1)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = (not args.fp32) and device.startswith("cuda")
    torch.backends.cudnn.benchmark = True
    if device.startswith("cuda"):
        torch.cuda.set_device(0)

    G, scale = load_generator(args.ckpt, device)
    if args.channels_last:
        G = G.to(memory_format=torch.channels_last)
    if args.compile:
        try:
            G = torch.compile(G)  # PyTorch 2.x
            print("Compiled generator with torch.compile()")
        except Exception as e:
            print(f"torch.compile failed (continuing without): {e}")

    paths = list_images(args.lr_dir)
    if not paths:
        print(f"No images found in {args.lr_dir}"); return

    # group by size so we can batch frames of identical HxW
    sizes: Dict[Tuple[int,int], List[str]] = {}
    for p in paths:
        with Image.open(p) as im:
            W, H = im.size
        sizes.setdefault((H, W), []).append(p)

    os.makedirs(args.out_dir, exist_ok=True)
    ext = "." + args.out_ext.lower()

    total_fw, total_save, total_imgs = 0.0, 0.0, 0

    for (H, W), group in sizes.items():
        print(f"Processing {len(group)} image(s) of size {W}x{H} (LR) in batches of {args.batch}")
        # process in batches of images
        for i in range(0, len(group), max(1, args.batch)):
            batch_paths = group[i:i+max(1, args.batch)]
            # load (optionally threaded — PIL releases GIL in native decoder)
            imgs = [load_image(p) for p in batch_paths]  # CHW
            # if shapes mismatch in this batch, fall back to per-image
            same = all(img.shape == imgs[0].shape for img in imgs)
            if args.tile == 0 and args.batch > 1 and same:
                batch = torch.stack(imgs, dim=0)  # BxCxHxW
                if device.startswith("cuda"): torch.cuda.synchronize()
                t0 = time.perf_counter()
                sr_batch = forward_whole(G, batch, device, use_amp=use_amp, channels_last=args.channels_last)
                if device.startswith("cuda"): torch.cuda.synchronize()
                fwd_dt = time.perf_counter() - t0
                total_fw += fwd_dt; total_imgs += len(batch_paths)
                mpix_out = (sr_batch.shape[-2]*sr_batch.shape[-1]*len(batch_paths))/1e6
                print(f"  batch {i//max(1,args.batch)+1}: forward {fwd_dt:.3f}s ({mpix_out/fwd_dt:.1f} MPix/s)")

                # async save
                t1 = time.perf_counter()
                if args.async_save:
                    with ThreadPoolExecutor(max_workers=min(8, len(batch_paths))) as ex:
                        futs = []
                        for j, p in enumerate(batch_paths):
                            name = os.path.splitext(os.path.basename(p))[0]
                            out_path = os.path.join(args.out_dir, f"{name}_SR{ext}")
                            futs.append(ex.submit(save_image, sr_batch[j], out_path, ext,
                                                  args.webp_quality, args.jpg_quality, args.png_compress_level))
                        for _ in as_completed(futs): pass
                else:
                    for j, p in enumerate(batch_paths):
                        name = os.path.splitext(os.path.basename(p))[0]
                        out_path = os.path.join(args.out_dir, f"{name}_SR{ext}")
                        save_image(sr_batch[j], out_path, ext, args.webp_quality, args.jpg_quality, args.png_compress_level)
                write_dt = time.perf_counter() - t1
                total_save += write_dt
            else:
                # per-image path (also supports tiling + tile batching)
                for p, img in zip(batch_paths, imgs):
                    name = os.path.splitext(os.path.basename(p))[0]
                    out_path = os.path.join(args.out_dir, f"{name}_SR{ext}")
                    if device.startswith("cuda"): torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    if args.tile and args.tile > 0:
                        sr = forward_tiled_batched(G, img, device, scale,
                                                   tile=args.tile, pad=args.tile_pad,
                                                   tile_batch=args.tile_batch,
                                                   use_amp=use_amp, channels_last=args.channels_last)
                    else:
                        sr = forward_whole(G, img.unsqueeze(0), device, use_amp=use_amp, channels_last=args.channels_last)[0]
                    if device.startswith("cuda"): torch.cuda.synchronize()
                    fwd_dt = time.perf_counter() - t0
                    t1 = time.perf_counter()
                    save_image(sr, out_path, ext, args.webp_quality, args.jpg_quality, args.png_compress_level)
                    write_dt = time.perf_counter() - t1
                    mpix_out = (sr.shape[-2]*sr.shape[-1])/1e6
                    print(f"{os.path.basename(p)} | {W}x{H} -> {sr.shape[-2]}x{sr.shape[-1]} "
                          f"| forward {fwd_dt:.3f}s ({mpix_out/fwd_dt:.1f} MPix/s) | save {write_dt:.3f}s")

    print(f"TOTAL | forward {total_fw:.2f}s | save {total_save:.2f}s | images {total_imgs}")
    if device.startswith("cuda"):
        print("Tip: for accurate GPU util, try:  nvidia-smi dmon -s u -d 1")

if __name__ == "__main__":
    main()
