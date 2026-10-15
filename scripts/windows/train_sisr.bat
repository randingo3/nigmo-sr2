@echo off
rem Supervised EDSR (was SISR\_train.bat)
cd /d "%~dp0..\.."
python scripts\train_sisr.py supervised --config configs\sisr\edsr_paired.yaml --exp_name dbpromoimages-v2 --dataset dbpromoimages --pretrained checkpoints\dbpromoimages\sisr_x2_r115_f64_159000.pt
pause
