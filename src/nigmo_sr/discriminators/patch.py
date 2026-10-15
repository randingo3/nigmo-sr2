"""Spectral-norm PatchGAN discriminator (spatial: in_ch=3, temporal triplets: in_ch=9)."""
import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm as SN

def snconv(in_c, out_c, k=3, s=1, p=1, spectral=True):
    conv = nn.Conv2d(in_c, out_c, k, s, p)
    return SN(conv) if spectral else conv

class PatchDiscriminator(nn.Module):
    """
    Lightweight spectral-norm PatchGAN. Returns patch logits and intermediate features
    for feature matching. No BN to keep D stable with SN + AMP.
    """
    def __init__(self, in_ch=3, base=64, n_layers=4, spectral=True):
        super().__init__()
        ch = base
        blocks = []
        # first block (no downsample)
        blocks.append(nn.Sequential(
            snconv(in_ch, ch, 3, 1, 1, spectral), nn.LeakyReLU(0.2, True)
        ))
        # strided blocks
        for _ in range(n_layers):
            out_c = min(ch * 2, 512)
            blocks.append(nn.Sequential(
                snconv(ch, out_c, 4, 2, 1, spectral), nn.LeakyReLU(0.2, True)
            ))
            ch = out_c
        self.blocks = nn.ModuleList(blocks)
        self.out = snconv(ch, 1, 3, 1, 1, spectral)

    def forward(self, x, return_feats=False):
        feats = []
        h = x
        for blk in self.blocks:
            h = blk(h)
            feats.append(h)
        logits = self.out(h)  # Bx1xH'×W'
        if return_feats:
            return logits, feats
        return logits


def make_temporal_discriminator(base=64, n_layers=4, frames=3, spectral=True):
    """Discriminator over ``frames`` consecutive RGB frames stacked on channels."""
    return PatchDiscriminator(in_ch=3 * frames, base=base, n_layers=n_layers, spectral=spectral)
