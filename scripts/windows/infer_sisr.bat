@echo off
rem SISR inference, arch auto-detected (was SISR\_infer.bat and _infer_unet.bat)
cd /d "%~dp0..\.."
python scripts\infer_sisr.py --ckpt models\augtest4_v3-18k.pt --lr_dir LR --out_dir results --batch 3 --channels_last --out_ext png --webp_quality 95 --async_save
pause
