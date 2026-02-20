import torch

ckpt_path = "augtest-s3-6k.pt"      # the one that contains G/D/opt/...
out_path  = "augtest-s3-6k_g.pt"

ckpt = torch.load(ckpt_path, map_location="cpu")
torch.save(ckpt["G"], out_path)
print("saved", out_path)
