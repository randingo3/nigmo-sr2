@echo off
rem BasicVSR++ (was VSR\_train_bvsrpp.bat)
cd /d "%~dp0..\.."
python scripts\train_vsr.py basicvsrpp --config configs\vsr\basicvsrpp_x2.yaml --exp_name monsteroverfit_basicvsrpp_temporal_x2_native_t12b2 --dataset monsteroverfit --pretrained checkpoints\monsteroverfit_basicvsrpp_temporal_x2\basicvsrpp_ckpt_step0004500.pt
pause
