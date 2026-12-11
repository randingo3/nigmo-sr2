@echo off
title DAT (large) 100k — augtest4-dat-large-unetd
cd /d S:\_upscaling\nigmo-sr

echo ============================================================================
echo  Resuming DAT (large) on augtest4: step 20,000 -^> 100,000
echo  Log: checkpoints\augtest4-dat-large-unetd\train.log
echo  Press Ctrl+C once at any time to stop cleanly and save _last_G_ema.pt
echo ============================================================================
echo.

py -3.10 -u scripts\train_sisr.py gan-hronly ^
  --config configs\sisr\dat_large_augtest4.yaml ^
  --data_root T:\_CodexProjects\_Upscaling\_datasets ^
  --dataset augtest4 ^
  --val_lr_dir results\val_benchmarks\augtest4_x2\valLR ^
  --out_root checkpoints ^
  --exp_name augtest4-dat-large-unetd ^
  --resume checkpoints\augtest4-dat-large-unetd\sisr_gan_dat_x2_last_GD.pt ^
  --steps 100000 ^
  --val_every 1000 ^
  --val_save_every 1000
