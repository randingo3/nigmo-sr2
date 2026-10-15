@echo off
rem VSR inference, arch read from the checkpoint (was VSR\_infer_fast.bat)
cd /d "%~dp0..\.."
python scripts\infer_vsr.py --weights models\compositesim_test3_distilled_10block-5k.pt --lr_root LR --out_root results --precision fp16
pause
