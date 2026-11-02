@echo off
rem VSR inference, arch read from the checkpoint (was VSR\_infer_fast.bat)
cd /d "%~dp0..\.."
python scripts\infer_vsr.py --weights models\monster-final-cutdown-nigmosr-18k.pt --temporal_mode offset_attn ^
  --lr_root LR\mons_baddetail ^
  --out_root results\mons_baddetail_oldmodel ^
  --scale 2 --T 5 --n_feats 64 --n_resblocks 115 --precision fp16
pause
