@echo off
rem VSRNet offset_attn GAN (was VSR\_train.bat)
cd /d "%~dp0..\.."
python scripts\train_vsr.py gan --config configs\vsr\vsrnet_offset_attn_gan.yaml --exp_name vsrgittest --dataset banding
pause
