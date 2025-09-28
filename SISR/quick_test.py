from torch.utils.data import DataLoader
from sisr_data import TileSRDataset
from sisr_losses import CompositeLoss
import torch

ds = TileSRDataset(
    hr_dir="path/to/your/hr_tiles",
    hr_crop_size=128,      # change to 192/256 as needed
    scale=2,               # 1, 2, or 4
    crop_mode="center",    # or "random"
    antialias=True,
    add_blur_prob=0.2,
    add_noise_prob=0.2,
    degrade_on_1x=False,
)
dl = DataLoader(ds, batch_size=8, shuffle=True, num_workers=4, pin_memory=True)

crit = CompositeLoss(
    pixel_mode="l1",
    l_pix=1.0, l_grad=0.1, l_freq=0.05, l_perc=0.0,  # crisp without perceptual to start
    freq_cutoff=0.25
)

lr, hr = next(iter(dl))
print(lr.shape, hr.shape)  # expect [B,3,64,64] vs [B,3,128,128] for scale=2 & crop=128

# fake model output sanity:
pred = torch.rand_like(hr)
print("loss:", float(crit(pred, hr)))