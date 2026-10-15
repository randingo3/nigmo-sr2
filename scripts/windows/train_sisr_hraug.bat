@echo off
rem HR-only BlindSR UNet GAN (was SISR\_train_HRaug.bat)
cd /d "%~dp0..\.."
python scripts\train_sisr.py gan-hronly --config configs\sisr\blindsr_unet_hronly.yaml --exp_name augtest_lightlinestrial --dataset augtest_lightlinestrial
pause
