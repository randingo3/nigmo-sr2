@echo off
rem SISR inference for every subfolder of LR\ (was SISR\batchLR.py)
cd /d "%~dp0..\.."
python scripts\batch_infer_sisr.py --ckpt models\augtest3-p2p3-s2-114k.pt --lr_root LR --out_root results --batch 2 --channels_last --async_save
pause
