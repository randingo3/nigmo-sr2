@echo off
rem BasicVSR++ (was VSR\_train_bvsrpp.bat)
cd /d "%~dp0..\.."
python scripts\train_vsr.py basicvsrpp --config configs\vsr\basicvsrpp_x2.yaml --exp_name monsterquickpantest_basicvsrpp_temporal_x2_native_t30b2 --dataset monsterquickpantest --T 30 --pretrained checkpoints\monsteroverfit_basicvsrpp_temporal_x2\basicvsrpp_ckpt_step0004500.pt
pause
