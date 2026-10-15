"""Hinge GAN losses and discriminator feature matching."""
import torch
import torch.nn.functional as F

def d_hinge(real_logits, fake_logits):
    # logits are Bx1xhxw; average across all dims
    return F.relu(1 - real_logits).mean() + F.relu(1 + fake_logits).mean()

def g_hinge(fake_logits):
    return -fake_logits.mean()

def feature_matching(real_feats, fake_feats):
    """
    L1 between discriminator intermediate features (real vs fake). D is not updated
    by this term (we detach real feats in the trainer).
    """
    loss = 0.0
    for rf, ff in zip(real_feats, fake_feats):
        loss = loss + (rf.detach() - ff).abs().mean()
    return loss
