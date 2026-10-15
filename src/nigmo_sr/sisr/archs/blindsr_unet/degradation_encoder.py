"""Global degradation embedding that conditions every BlindSRUNet block (via FiLM)."""
import torch.nn as nn


class DegradationEncoder(nn.Module):
    def __init__(self, in_ch=3, base_ch=32, embed_dim=256):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, 1, 1), nn.GELU(),
            nn.Conv2d(base_ch, base_ch, 3, 2, 1), nn.GELU(),
            nn.Conv2d(base_ch, base_ch * 2, 3, 2, 1), nn.GELU(),
            nn.Conv2d(base_ch * 2, base_ch * 4, 3, 2, 1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(base_ch * 4, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, x):
        x = self.body(x)
        return self.proj(x)
