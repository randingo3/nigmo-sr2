@echo off
rem Paired EDSR GAN (was SISR\_train_gan.bat)
cd /d "%~dp0..\.."
python scripts\train_sisr.py gan --config configs\sisr\edsr_gan_paired.yaml --exp_name testingpretrain_2 --dataset dbpromoimages --pretrained models\dbpromoimages-v3-27k_GD.pt
pause
