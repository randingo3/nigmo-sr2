# nigmo-sr

Single-image (SISR) and video (VSR) super-resolution: training, inference and
synthetic degradation tooling, as one installable package (`nigmo_sr`).

| Task | Architectures |
| --- | --- |
| SISR | EDSR-Lite, BlindSR UNet (degradation-conditioned, `tiny`/`small`/`large`/`xl` presets) |
| VSR  | VSRNet (sliding window, offset alignment + temporal attention), PropVSR (bidirectional propagation, optional causal post-trunk refiner), BasicVSR++ |

## Install

```bash
pip install -e .            # core (torch, torchvision, numpy, pillow, pyyaml)
pip install -e .[video]     # + opencv / PyAV for video inference, distillation, video degradations
pip install -e .[lpips,dev] # + LPIPS metric, pytest
```

Colab: clone the repo, then run `!pip install -e /content/nigmo-sr`. The scripts in
`scripts/` also work from a plain checkout without installing; they add `src/` to
the import path themselves.

## Layout

```
configs/            YAML recipes (sisr/, vsr/); every key is a CLI flag, CLI flags win
scripts/            entry points (train_sisr.py, train_vsr.py, infer_*.py, ...)
scripts/windows/    .bat launchers (run from anywhere; they cd to the repo root)
src/nigmo_sr/
  common/           blocks, warping, checkpoints, config, logging, image/video IO, runtime
  losses/           composite (SISR/VSR variants), adversarial, temporal
  metrics/          PSNR/SSIM, LPIPS
  discriminators/   spectral-norm PatchGAN
  sisr/             archs/ (edsr, blindsr_unet/), data/, degradation/, train/, inference/
  vsr/              archs/ (vsrnet/, propvsr/, basicvsrpp/), data/, train/, distill/, inference/
  apps/degrade_lab/ Image Script Lab (Tk GUI for designing degradation presets)
  apps/video_lab/   Video Script Lab
  apps/train_launcher/ Training Launcher (Tk GUI that builds training command lines)
tests/              regression suite (pytest, CPU, ~15 s)
Image Script Lab.pyw  double-click launcher: image degradation preset builder
Video Script Lab.pyw  double-click launcher: video degradation preset builder
Training Launcher.pyw double-click launcher: training command builder (local / Colab)
docs/               restructure plan
```

## Data layout

```
data/<dataset>/HR, LR, valHR, valLR           # local:  --host local --data_root data --dataset <dataset>
/content/dataset/HR, LR, valHR, valLR          # Colab:  --host colab  (or set NIGMO_COLAB_ROOT)
```

SISR folders hold images directly. VSR folders hold one sub-folder per sequence
(`HR/<seq>/00000.png`, ...). LR/HR frames are paired by file name. The HR-only
SISR trainer needs `HR/` and `valHR/` only.

## Training

All commands run from the repo root. Outputs go to `checkpoints/<exp_name>/`,
which holds the checkpoints, `train.log`, `args.yaml` (fully resolved flags) and
validation images. An existing folder is archived, unless you are resuming with `--resume`.

```bash
# SISR: HR-only BlindSR UNet with on-the-fly degradations
python scripts/train_sisr.py gan-hronly --config configs/sisr/blindsr_unet_hronly.yaml --exp_name myrun --dataset mydata

# SISR: paired LR/HR GAN (EDSR by default; --arch blindsr_unet works too)
python scripts/train_sisr.py gan --config configs/sisr/edsr_gan_paired.yaml --exp_name myrun --dataset mydata --pretrained G.pt

# SISR: supervised (no GAN)
python scripts/train_sisr.py supervised --config configs/sisr/edsr_paired.yaml --exp_name myrun --dataset mydata

# VSR: VSRNet / PropVSR / PropVSR + causal refiner
python scripts/train_vsr.py gan --config configs/vsr/vsrnet_offset_attn_gan.yaml --exp_name myrun --dataset mydata
python scripts/train_vsr.py gan --config configs/vsr/propvsr_causal_gan.yaml --exp_name myrun --dataset mydata --pretrained prop.pt

# VSR: BasicVSR++
python scripts/train_vsr.py basicvsrpp --config configs/vsr/basicvsrpp_x2.yaml --exp_name myrun --dataset mydata
```

Run `python scripts/train_sisr.py <mode> -h` (or `train_vsr.py`) for every flag.

**Training Launcher**: double-click `Training Launcher.pyw` (or run `python scripts/train_launcher.py`).
It only needs tkinter and PyYAML, not torch. How it works:
- Pick a trainer, and optionally one of its configs.
- Every flag of that trainer appears as a form field, grouped, with hover help and a flag search.
  The form is built from the trainer's own argparse parser, so new flags show up automatically.
- The command updates as you edit. It holds only the flags that differ from the defaults (or
  from the config), and it is checked by the trainer's own parser and validation, so mistakes
  show before you run anything.
- Pick **Local** (PowerShell, cmd or bash, with an optional Python path) or **Colab** (a `%%bash`
  cell or `!python` one-liner, with `--host colab` set). Then **Copy** it, **Run in new terminal**,
  or **Save…** it as a script.
- **Save as config…** writes the current flags as a YAML file for `--config`.
- Your last settings for each trainer are remembered (in `~/.nigmo_sr/train_launcher.json`).
`--resume` restores an exact training state. `--pretrained` takes generator
weights in any format. For VSR it also accepts a SISR EDSR checkpoint, which is
mapped into the VSR trunk, or a deeper PropVSR checkpoint with `--distill`.

## Inference

The architecture and its size come from the checkpoint, so size flags are only needed as overrides.

```bash
python scripts/infer_sisr.py --ckpt G.pt --lr_dir LR --out_dir results --batch 2 --channels_last --async_save
python scripts/batch_infer_sisr.py --ckpt G.pt --lr_root LR --out_root results     # every subfolder of LR/
python scripts/infer_vsr.py --weights G.pt --lr_root LR --out_root results --precision fp16
```

`infer_vsr.py` handles VSRNet, PropVSR (incl. causal) and BasicVSR++. It reads every
video file (written as UTVideo `.avi`, which needs `ffmpeg`) and every image-sequence
folder in `--lr_root`. To shrink a PropVSR on the fly, use
`--n_resblocks 10 --distill`. To do it ahead of time, use `scripts/distill_vsr.py`.

## Checkpoints

New generator files are `{"G": state_dict, "arch": {...}, "format": 2}`. Full
training checkpoints also carry `arch`. Every older format still loads, including
`{"G"}`, `{"model"}`, raw state dicts and `module.`-prefixed weights.
`python scripts/extract_generator.py full_GD.pt G.pt` strips optimizers and discriminators.

## Degradations

The HR-only trainer synthesizes LR images by sampling a random preset from
`src/nigmo_sr/sisr/degradation/presets/training.py`. Each preset is a list of steps
(`op` + parameter ranges + `probability`). A snapshot of the presets is copied into
each run folder.

- Preview a preset: `python -m nigmo_sr.sisr.degradation.preview HR.png -n 25 --preset NAME`
- Design one interactively with **Image Script Lab**: double-click `Image Script Lab.pyw` in the repo root
  (or run `python scripts/degrade_lab.py`). It needs only Pillow and numpy, not torch. If the
  Python that Windows uses for `.pyw` files lacks them, the launcher switches to another installed
  Python that has them.
  - **Add Filter** adds any filter from the menu to the end of the chain.
  - The **Controls** tab shows the chain as blocks. Each block has sliders, value boxes and dropdowns.
    Drag a block by its ⠿ handle to reorder it, use its checkbox to switch it on or off, and use
    ⧉ / ✕ to duplicate or delete it. Hover over a parameter to see what it does. The popup highlights
    what the current value means (the low or high end, or a special value such as 0 = off) and
    updates as you drag.
  - The **Script** tab shows the same chain as Python. Editing either tab updates the other.
    Commented-out filter lines appear as blocks that are switched off. Comment lines above a filter
    become its label. Any other code is kept verbatim as a "custom code" block.
  - **Live preview** re-renders as you edit. For plain filter chains, each filter's output is cached,
    so a change only re-runs that filter and the ones after it.
  - **Save Preset** keeps the script in `presets/lab_scripts.py`. **Export Stack → training presets**
    converts it into a randomized step preset in `presets/training.py`, which the HR-only trainer
    samples from.
  - Adding a filter to the lab takes three steps: write the function in `sisr/degradation/filters.py`, add one
    `FilterSpec` (slider ranges / choices) in `sisr/degradation/filter_specs.py`, then describe its
    parameters in `sisr/degradation/param_help.py` (a test checks every parameter has a description).

## Video degradations

Video degradation lives in `src/nigmo_sr/vsr/degradation/`. A clip is a list of frames. **Every image
filter works on video** and is applied to each frame. **Temporal filters** see the whole clip:

- **Micro Shimmer**: fine detail jitters and flickers from frame to frame while flat areas stay
  stable, as with old telecined, oversharpened or badly scaled video. It works by re-adding the detail
  band each frame with a smooth random sub-pixel displacement and a gain flicker. *Persistence* sets
  how fast it changes.
- **MPEG-2 Compression**: a real MPEG-2 encode/decode through libavcodec (PyAV, with an ffmpeg-CLI
  fallback). It produces genuine blocking, mosquito noise, GOP pulsing and motion-compensation errors.
  It takes about 15–30 ms per 16-frame 256×256 clip, so it is usable as a training-time augmentation.
  Controls for motion-compensation problems (ghost trails, smeared motion, stuck grain):
  - *bitrate cap (bpp)*: the main lever. Above 0 it replaces the fixed quantizer with a capped
    bitrate in bits per pixel per frame (about 0.6 is decent, 0.15 is starved, and 0.08 or less hits
    the codec's floor). The cap is a pressure, not an exact target: hard content overshoots it. At a
    fixed quantizer the encoder just intra-codes badly predicted blocks, but under a cap it can't, so
    the options below hurt about 3–4 dB instead of about 0.5–1 dB.
  - *motion search*: set it to `zero` to switch the search off.
  - *search range (px)*: limits motion vectors, so anything faster is mispredicted.
  - *vector penalty*: makes motion vectors costly, which gives a "lazy" encoder that prefers no
    motion.
  - *interlaced*: field DCT and field motion estimation, as in broadcast and DVD.

- **Composite Video (NTSC)**: an NTSC composite encode/decode, ported from ld-decode-tools
  (`ld-chroma-encoder` and `ld-chroma-decoder`'s comb filter). Colour is modulated onto a 3.58 MHz
  subcarrier on top of brightness, then separated again. That separation produces the artefacts:
  fine luma detail decoded as colour (rainbowing), and colour left in luma (dots). The subcarrier
  phase flips every frame, so the dots crawl. *Decoder* picks the TV:
  - `1d` notch filter: rainbows on all fine detail;
  - `2d` line comb: clean vertical detail, but rainbows on diagonals and hanging dots on horizontal
    colour edges;
  - `3d` frame comb: clean while the picture is still, artefacts only on motion.

  Training preset: `ntsc_composite_tv`.

- **Add Grain / Noise**: one noise type per filter; stack several to mix them. The types are:
  - `gaussian` sensor noise;
  - clumpy `film` grain;
  - `blotchy` low-frequency mottling;
  - analogue `snow`;
  - `row` / `column` banding and fixed-pattern noise;
  - `impulse` (salt & pepper, dead pixels).

  *Tone response* sets where the noise is strongest: flat, shadows, film-like midtones, highlights,
  `shot` (photon noise) or `multiplicative` (speckle). *Colour* goes from mono grain to full RGB
  noise. *Stuck* freezes part of the pattern across frames.
- **Degrain (spatio-temporal)**: a deliberately imperfect degrainer for footage that was cleaned
  badly. It has:
  - temporal averaging over up to ±3 frames, where a high threshold produces ghost trails;
  - optional 16 px block-matching motion compensation: wrong vectors, or motion beyond ±8 px per
    frame, leave blocky smears;
  - edge-preserving spatial smoothing: a high threshold looks waxy, and a small radius leaves
    blotches;
  - grain retention, and sharpening afterwards.

  Training preset: `grain_imperfect_degrain`.

**Video Script Lab**: double-click `Video Script Lab.pyw` (or run `python scripts/video_lab.py`).
It needs Pillow, numpy and PyAV (`pip install av`), not torch. It works like Image Script Lab, with
Add Filter (including a Temporal group), Controls and Script tabs, and live preview. It also lets you:

- open a video or a folder of frames, pick a segment (start, length, preview scale), then scrub or
  play the before/after. Only that segment is decoded and rendered. Its frames render in parallel,
  and after a change the frame you're viewing appears first (when no temporal filter comes after
  the change). Moving a slider again stops the outdated render. For large sources, a 50% preview
  scale is about 4x faster again;
- use **Import Image Preset...** to run any Image Script Lab preset on every frame;
- **Save Preset** to `vsr/degradation/presets/lab_scripts.py`;
- **Export → video training presets** to write a randomizable step preset to
  `vsr/degradation/presets/training.py`.

**HR-only VSR training** uses the video presets as on-the-fly augmentation. Only `HR/<seq>/` and
`valHR/<seq>/` folders are needed:

```bash
python scripts/train_vsr.py gan --config configs/vsr/propvsr_hronly_gan.yaml --exp_name myrun --dataset mydata
```

- **One draw per clip.** Each training window gets one random crop and flip shared by all frames.
  Its LR comes from `degrade_clip`: a random preset (or `--degrade_preset NAME`) with parameters
  sampled once per clip. With probability `1 - lr_degrade_prob` the LR is a clean bicubic downscale.
- `--degrade_pad_hr` reflect-pads before degrading, then crops back.
- Validation reports `[VAL/clean]` and seeded `[VAL/degraded]` results. Each run copies the presets
  to `video_degrade_presets.py`, and `--save_lr_augs` saves the first LR/HR window.
- **Using it elsewhere:** the datasets are `vsr.data.HROnlyVSRSeqDataset` / `HROnlyVSRValDataset`,
  which return the same format as the paired ones. To use the degradation directly:
  `from nigmo_sr.vsr.degradation import degrade_clip; lr = degrade_clip(hr_frames, (w // 2, h // 2))`.

## Tests

```bash
pytest -q
```

The suite pins the behaviour of the original scripts: state-dict keys (so old
checkpoints keep loading), forward outputs of every architecture, losses, degradation
presets, dataset samples and inference helpers. See `tests/README.md`.

## Migrating from the old `SISR/` / `VSR/` scripts

| Old | New |
| --- | --- |
| `SISR/train_sisr.py` | `scripts/train_sisr.py supervised` |
| `SISR/train_sisr_gan.py` | `scripts/train_sisr.py gan` |
| `SISR/train_sisr_gan_hronly.py` | `scripts/train_sisr.py gan-hronly` |
| `SISR/infer_sisr_gan.py`, `infer_sisr_gan_unet.py` | `scripts/infer_sisr.py` |
| `SISR/batchLR.py` | `scripts/batch_infer_sisr.py` |
| `SISR/checkpoints/extract_G_from_GD.py` | `scripts/extract_generator.py` |
| `SISR/degradation_modules/image_script_lab.py` | double-click `Image Script Lab.pyw` (or `scripts/degrade_lab.py`) |
| `VSR/train_vsr_gan.py` | `scripts/train_vsr.py gan` (`--hr_only` for HR-only data) |
| `VSR/train_basicvsrpp.py` | `scripts/train_vsr.py basicvsrpp` |
| `VSR/vsr_infer.py`, `vsr_infer_fast.py`, `basicvsrpp_infer_fast.py` | `scripts/infer_vsr.py` |
| `_*.bat` | `scripts/windows/*.bat` + `configs/` |

The old flags are accepted. `--expname` still works as an alias of `--exp_name`, and
`--host` now defaults to `local`. Behaviour changes, all deliberate fixes:

- `supervised`: the recipe that used to be hard-coded in `main()` is now a set of flags
  with the same defaults. `--data_root` and `--hr_crop` now apply to training, not only validation.
- VSRNet `stack_only`: the 1×1 fusion conv is now a real, trained layer. Before, it was
  re-created with random weights on every forward call.
- VSR `--pretrained` with a SISR checkpoint now maps EDSR weights into the VSR trunk.
  Before, it was mis-detected as a VSR checkpoint and only partly loaded.
- VSRNet inference uses the training crop (`lr_train_crop`) stored with the checkpoint.
  Before, it always assumed 64.
- VSR inference loads strictly: an architecture mismatch is an error, not a silent partial load.
- Checkpoint-free arch inference now detects x1 EDSR and x4 BlindSR UNet correctly.
- Resuming no longer archives the run folder.
