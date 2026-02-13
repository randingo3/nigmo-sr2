python train_vsr_gan.py --exp_name bandingtest2 --pretrain models/bandingtest-3.6k.pt --dataset banding --scale 2 --hr_crop 256 --T 5 --batch 5 --steps 200000 --val_every 200 --val_save_every 200 --val_crop 256 --adv_warmup 500 --temporal_mode propagation --amp
pause
