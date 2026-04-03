import os
import glob
import time
from typing import Dict, List, Tuple, Any
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from sisr_model import EDSRLite, BlindSRUNet, make_generator, _PRESETS

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def list_images(d: str) -> List[str]:
    return sorted([p for p in glob.glob(os.path.join(d, "*")) if p.lower().endswith(EXTS)])


def load_image(path: str) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    arr = np.array(img, dtype=np.uint8)
    t = torch.from_numpy(arr).permute(2, 0, 1).contiguous().float() / 255.0
    return t


def save_image(t: torch.Tensor, path: str, ext: str, webp_quality=95, jpg_quality=95, png_compress_level=1):
    t = (t.clamp(0, 1) * 255.0).round().byte().cpu().numpy()
    arr = np.transpose(t, (1, 2, 0))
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
    out = dict(sd)
    if any(k.startswith("module.") for k in out.keys()):
        out = {k.replace("module.", "", 1): v for k, v in out.items()}
    return out


def _extract_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict) and "G" in ckpt:
        return ckpt["G"]
    if isinstance(ckpt, dict) and "model" in ckpt:
        return ckpt["model"]
    return ckpt


def infer_edsr_from_state(sd: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    sd = dict(sd)
    head_w = None
    for k in ("head.weight", "model.head.weight"):
        if k in sd:
            head_w = sd[k]
            break
    if head_w is None:
        for k in list(sd.keys()):
            if k.endswith("head.weight"):
                pref = k.split("head.weight")[0]
                sd = {kk.replace(pref, "", 1): vv for kk, vv in sd.items()}
                head_w = sd["head.weight"]
                break
    if head_w is None:
        raise RuntimeError("Could not infer EDSR config from checkpoint")

    n_feats = int(head_w.shape[0])
    body_ids = set()
    for k in sd.keys():
        if k.startswith("body."):
            parts = k.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                body_ids.add(int(parts[1]))
    n_resblocks = (max(body_ids) + 1) if body_ids else 0

    tail_convs = [k for k in sd.keys() if k.startswith("tail.0.") and k.endswith(".weight")]
    scale = 4 if len(set(int(k.split(".")[2]) for k in tail_convs)) >= 2 else 2
    k = int(head_w.shape[-1])
    return dict(arch="edsr", scale=scale, n_feats=n_feats, n_resblocks=n_resblocks, kernelsize=k)


def infer_unet_from_state(sd: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {"arch": "blindsr_unet"}

    stem_w = sd["stem.0.weight"]
    base_ch = int(stem_w.shape[0])
    cfg["base_ch"] = base_ch

    down1_w = sd["down1.op.0.weight"]
    down2_w = sd["down2.op.0.weight"]
    dims = [base_ch, int(down1_w.shape[0]), int(down2_w.shape[0])]
    cfg["ch_mults"] = tuple(d // base_ch for d in dims)

    def count_stage(prefix: str) -> int:
        idxs = []
        for k in sd.keys():
            if k.startswith(prefix):
                parts = k.split(".")
                if len(parts) > 2 and parts[1] == "blocks" and parts[2].isdigit():
                    idxs.append(int(parts[2]))
        return (max(idxs) + 1) if idxs else 0

    enc_depths = (
        count_stage("enc1.blocks."),
        count_stage("enc2.blocks."),
        count_stage("enc3.blocks."),
    )
    dec_depths = (
        count_stage("dec2.blocks."),
        count_stage("dec1.blocks."),
    )
    bottleneck_depth = count_stage("bottleneck.blocks.")
    cfg["enc_depths"] = enc_depths
    cfg["dec_depths"] = dec_depths
    cfg["bottleneck_depth"] = bottleneck_depth

    cond_dim = int(sd["deg_encoder.proj.1.weight"].shape[0])
    cfg["cond_dim"] = cond_dim

    dw_kernel = int(sd["enc1.blocks.0.dw.weight"].shape[-1])
    cfg["dw_kernel_size"] = dw_kernel

    hidden2 = int(sd["enc1.blocks.0.pw1.weight"].shape[0])
    dim = int(sd["enc1.blocks.0.pw1.weight"].shape[1])
    cfg["expansion"] = float(hidden2 // 2) / float(dim)

    cfg["dropout"] = 0.0

    attn_blocks = []
    for k in sd.keys():
        if k.startswith("bottleneck.blocks.") and ".attn.qkv.weight" in k:
            parts = k.split(".")
            if len(parts) > 2 and parts[2].isdigit():
                attn_blocks.append(int(parts[2]))
    attn_blocks = sorted(set(attn_blocks))
    if attn_blocks:
        first_attn = attn_blocks[0]
        attn_every = attn_blocks[1] - attn_blocks[0] if len(attn_blocks) > 1 else 1
        cfg["attn_every"] = attn_every
        bottleneck_dim = dims[2]
        preset_heads = None
        for p in _PRESETS.values():
            if p["base_ch"] == base_ch and p["cond_dim"] == cond_dim and p["bottleneck_depth"] == bottleneck_depth:
                preset_heads = p["attn_heads"]
                cfg["attn_window"] = p["attn_window"]
                break
        cfg["attn_heads"] = preset_heads or 8
        cfg.setdefault("attn_window", 8)
    else:
        cfg["attn_every"] = 0
        cfg["attn_heads"] = 8
        cfg["attn_window"] = 8

    if "sr_head.0.weight" in sd:
        first = sd["sr_head.0.weight"]
        scale = int(round((first.shape[0] / first.shape[1]) ** 0.5))
        cfg["scale"] = scale
        cfg["upsample_mode"] = "pixelshuffle"
    else:
        cfg["upsample_mode"] = "interp"
        if "out_scale" in sd and "sr_head.2.weight" in sd:
            scale = 2
        else:
            scale = 1
        cfg["scale"] = scale

    matched_preset = None
    for name, p in _PRESETS.items():
        if (
            p["base_ch"] == cfg["base_ch"]
            and p["ch_mults"] == cfg["ch_mults"]
            and p["enc_depths"] == cfg["enc_depths"]
            and p["bottleneck_depth"] == cfg["bottleneck_depth"]
            and p["dec_depths"] == cfg["dec_depths"]
            and p["cond_dim"] == cfg["cond_dim"]
        ):
            matched_preset = name
            break
    cfg["model_preset"] = matched_preset or "custom"
    return cfg


def infer_arch_and_config(sd: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    if any(k.startswith("deg_encoder.") for k in sd.keys()) or "stem.0.weight" in sd:
        return infer_unet_from_state(sd)
    return infer_edsr_from_state(sd)


def build_model_from_inferred(cfg: Dict[str, Any]):
    if cfg["arch"] == "edsr":
        model = EDSRLite(
            scale=cfg["scale"],
            n_feats=cfg["n_feats"],
            n_resblocks=cfg["n_resblocks"],
            k=cfg["kernelsize"],
        )
        return model, cfg["scale"]

    model = BlindSRUNet(
        scale=cfg["scale"],
        in_ch=3,
        out_ch=3,
        base_ch=cfg["base_ch"],
        ch_mults=cfg["ch_mults"],
        enc_depths=cfg["enc_depths"],
        bottleneck_depth=cfg["bottleneck_depth"],
        dec_depths=cfg["dec_depths"],
        cond_dim=cfg["cond_dim"],
        expansion=cfg["expansion"],
        dw_kernel_size=cfg["dw_kernel_size"],
        attn_heads=cfg["attn_heads"],
        attn_window=cfg["attn_window"],
        attn_every=cfg["attn_every"],
        dropout=cfg["dropout"],
        upsample_mode=cfg["upsample_mode"],
    )
    return model, cfg["scale"]


def load_generator(ckpt_path: str, device: str, force_arch: str = "auto"):
    ckpt = torch.load(ckpt_path, map_location=device)
    sd = _strip_prefix(_extract_state_dict(ckpt))

    inferred = infer_arch_and_config(sd)
    if force_arch != "auto" and force_arch != inferred["arch"]:
        raise ValueError(f"Checkpoint looks like arch={inferred['arch']}, but --arch={force_arch} was requested")

    G, scale = build_model_from_inferred(inferred)
    missing, unexpected = G.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "State dict mismatch while loading generator.\n"
            f"Missing keys: {missing[:20]}{' ...' if len(missing) > 20 else ''}\n"
            f"Unexpected keys: {unexpected[:20]}{' ...' if len(unexpected) > 20 else ''}\n"
            f"Inferred config: {inferred}"
        )
    G = G.to(device)
    G.eval()

    if inferred["arch"] == "edsr":
        print(
            f"Loaded EDSR | scale x{scale}, feats {inferred['n_feats']}, "
            f"resblocks {inferred['n_resblocks']}, k {inferred['kernelsize']}"
        )
    else:
        print(
            f"Loaded BlindSRUNet | scale x{scale}, preset {inferred['model_preset']}, "
            f"base_ch {inferred['base_ch']}, enc {inferred['enc_depths']}, "
            f"bottleneck {inferred['bottleneck_depth']}, dec {inferred['dec_depths']}, "
            f"cond_dim {inferred['cond_dim']}, attn_every {inferred['attn_every']}"
        )
    return G, scale, inferred


@torch.no_grad()
def forward_whole(G, batch: torch.Tensor, device: str, use_amp: bool, channels_last: bool):
    batch = batch.to(device, non_blocking=True)
    if channels_last:
        batch = batch.to(memory_format=torch.channels_last)
    autocast = torch.cuda.amp.autocast(enabled=(use_amp and device.startswith("cuda")))
    with autocast:
        out = G(batch)
    return out.float().clamp_(0, 1)


@torch.no_grad()
def forward_tiled_batched(
    G,
    img: torch.Tensor,
    device: str,
    scale: int,
    tile: int,
    pad: int,
    tile_batch: int,
    use_amp: bool,
    channels_last: bool,
):
    C, H, W = img.shape
    tile = min(tile, H, W)
    img_pad = F.pad(img.unsqueeze(0), (pad, pad, pad, pad), mode="reflect")
    ys = list(range(0, H - tile, tile)) + [H - tile]
    xs = list(range(0, W - tile, tile)) + [W - tile]
    patches = []
    coords = []
    for y in ys:
        for x in xs:
            patch = img_pad[:, :, y : y + tile + 2 * pad, x : x + tile + 2 * pad]
            patches.append(patch)
            coords.append((y, x))

    sr = torch.zeros(C, H * scale, W * scale, device=device, dtype=torch.float32)
    for i in range(0, len(patches), tile_batch):
        batch = torch.cat(patches[i : i + tile_batch], dim=0)
        if channels_last:
            batch = batch.to(memory_format=torch.channels_last)
        batch = batch.to(device, non_blocking=True)
        autocast = torch.cuda.amp.autocast(enabled=(use_amp and device.startswith("cuda")))
        with autocast:
            sr_batch = G(batch)
        sr_batch = sr_batch.float()
        for j, (y, x) in enumerate(coords[i : i + tile_batch]):
            core = sr_batch[j, :, pad * scale : pad * scale + tile * scale, pad * scale : pad * scale + tile * scale]
            dy0, dy1 = y * scale, (y + tile) * scale
            dx0, dx1 = x * scale, (x + tile) * scale
            sr[:, dy0:dy1, dx0:dx1].copy_(core)
    return sr.clamp_(0, 1)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--lr_dir", type=str, default="LR")
    ap.add_argument("--out_dir", type=str, default="results")
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--arch", type=str, default="auto", choices=["auto", "edsr", "blindsr_unet"])
    ap.add_argument("--batch", type=int, default=1, help="images per forward (same HxW required)")
    ap.add_argument("--tile", type=int, default=0, help="LR tile size (0 = whole image)")
    ap.add_argument("--tile_pad", type=int, default=24, help="LR overlap/padding around each tile")
    ap.add_argument("--tile_batch", type=int, default=8, help="tiles per forward when tiling")
    ap.add_argument("--channels_last", action="store_true", help="NHWC for faster convs on Ampere")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model (PyTorch 2.x)")
    ap.add_argument("--fp32", action="store_true", help="disable AMP (use fp32)")
    ap.add_argument("--async_save", action="store_true", help="save images in a background thread")
    ap.add_argument("--out_ext", type=str, default="png", choices=["png", "webp", "jpg", "jpeg"])
    ap.add_argument("--webp_quality", type=int, default=95)
    ap.add_argument("--jpg_quality", type=int, default=95)
    ap.add_argument("--png_compress_level", type=int, default=1)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = (not args.fp32) and device.startswith("cuda")
    torch.backends.cudnn.benchmark = True
    if device.startswith("cuda"):
        torch.cuda.set_device(0)

    G, scale, inferred = load_generator(args.ckpt, device, force_arch=args.arch)
    if args.channels_last:
        G = G.to(memory_format=torch.channels_last)
    if args.compile:
        try:
            G = torch.compile(G)
            print("Compiled generator with torch.compile()")
        except Exception as e:
            print(f"torch.compile failed (continuing without): {e}")

    paths = list_images(args.lr_dir)
    if not paths:
        print(f"No images found in {args.lr_dir}")
        return

    sizes: Dict[Tuple[int, int], List[str]] = {}
    for p in paths:
        with Image.open(p) as im:
            W, H = im.size
        sizes.setdefault((H, W), []).append(p)

    os.makedirs(args.out_dir, exist_ok=True)
    ext = "." + args.out_ext.lower()
    total_fw, total_save, total_imgs = 0.0, 0.0, 0

    for (H, W), group in sizes.items():
        print(f"Processing {len(group)} image(s) of size {W}x{H} (LR) in batches of {args.batch}")
        for i in range(0, len(group), max(1, args.batch)):
            batch_paths = group[i : i + max(1, args.batch)]
            imgs = [load_image(p) for p in batch_paths]
            same = all(img.shape == imgs[0].shape for img in imgs)

            if args.tile == 0 and args.batch > 1 and same:
                batch = torch.stack(imgs, dim=0)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                sr_batch = forward_whole(G, batch, device, use_amp=use_amp, channels_last=args.channels_last)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                fwd_dt = time.perf_counter() - t0
                total_fw += fwd_dt
                total_imgs += len(batch_paths)
                mpix_out = (sr_batch.shape[-2] * sr_batch.shape[-1] * len(batch_paths)) / 1e6
                print(f"  batch {i // max(1, args.batch) + 1}: forward {fwd_dt:.3f}s ({mpix_out / fwd_dt:.1f} MPix/s)")

                t1 = time.perf_counter()
                if args.async_save:
                    with ThreadPoolExecutor(max_workers=min(8, len(batch_paths))) as ex:
                        futs = []
                        for j, p in enumerate(batch_paths):
                            name = os.path.splitext(os.path.basename(p))[0]
                            out_path = os.path.join(args.out_dir, f"{name}_SR{ext}")
                            futs.append(ex.submit(save_image, sr_batch[j], out_path, ext, args.webp_quality, args.jpg_quality, args.png_compress_level))
                        for _ in as_completed(futs):
                            pass
                else:
                    for j, p in enumerate(batch_paths):
                        name = os.path.splitext(os.path.basename(p))[0]
                        out_path = os.path.join(args.out_dir, f"{name}_SR{ext}")
                        save_image(sr_batch[j], out_path, ext, args.webp_quality, args.jpg_quality, args.png_compress_level)
                total_save += time.perf_counter() - t1
            else:
                for p, img in zip(batch_paths, imgs):
                    name = os.path.splitext(os.path.basename(p))[0]
                    out_path = os.path.join(args.out_dir, f"{name}_SR{ext}")
                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    if args.tile and args.tile > 0:
                        sr = forward_tiled_batched(
                            G,
                            img,
                            device,
                            scale,
                            tile=args.tile,
                            pad=args.tile_pad,
                            tile_batch=args.tile_batch,
                            use_amp=use_amp,
                            channels_last=args.channels_last,
                        )
                    else:
                        sr = forward_whole(G, img.unsqueeze(0), device, use_amp=use_amp, channels_last=args.channels_last)[0]
                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                    fwd_dt = time.perf_counter() - t0
                    t1 = time.perf_counter()
                    save_image(sr, out_path, ext, args.webp_quality, args.jpg_quality, args.png_compress_level)
                    write_dt = time.perf_counter() - t1
                    total_fw += fwd_dt
                    total_save += write_dt
                    total_imgs += 1
                    mpix_out = (sr.shape[-2] * sr.shape[-1]) / 1e6
                    print(
                        f"{os.path.basename(p)} | {W}x{H} -> {sr.shape[-2]}x{sr.shape[-1]} | "
                        f"forward {fwd_dt:.3f}s ({mpix_out / fwd_dt:.1f} MPix/s) | save {write_dt:.3f}s"
                    )

    print(f"TOTAL | forward {total_fw:.2f}s | save {total_save:.2f}s | images {total_imgs}")
    print(f"Model config: {inferred}")
    if device.startswith("cuda"):
        print("Tip: for accurate GPU util, try: nvidia-smi dmon -s u -d 1")


if __name__ == "__main__":
    main()
