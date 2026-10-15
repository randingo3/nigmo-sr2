"""Named BlindSRUNet size presets (``--model_preset``)."""

PRESETS = {
    "tiny": dict(base_ch=64, ch_mults=(1, 2, 4), enc_depths=(2, 3, 4), bottleneck_depth=6, dec_depths=(3, 2), cond_dim=128, attn_heads=4, attn_window=8, attn_every=2),
    "small": dict(base_ch=96, ch_mults=(1, 2, 4), enc_depths=(3, 4, 6), bottleneck_depth=8, dec_depths=(4, 3), cond_dim=192, attn_heads=6, attn_window=8, attn_every=2),
    "large": dict(base_ch=128, ch_mults=(1, 2, 4), enc_depths=(4, 6, 8), bottleneck_depth=16, dec_depths=(6, 4), cond_dim=256, attn_heads=8, attn_window=8, attn_every=2),
    "xl": dict(base_ch=160, ch_mults=(1, 2, 4), enc_depths=(5, 7, 10), bottleneck_depth=24, dec_depths=(7, 5), cond_dim=320, attn_heads=10, attn_window=8, attn_every=2),
}

# Backwards-compatible private name (older scripts imported it).
_PRESETS = PRESETS
