"""DAT (Dual Aggregation Transformer, ICCV 2023) presets."""

DAT_PRESETS = {
    "tiny": dict(
        embed_dim=64,
        depths=(4, 4, 4, 4),
        num_heads=(4, 4, 4, 4),
        split_size=(8, 16),
        expansion_factor=2.0,
    ),
    "small": dict(
        embed_dim=96,
        depths=(6, 6, 6, 6),
        num_heads=(4, 4, 4, 4),
        split_size=(8, 16),
        expansion_factor=2.0,
    ),
    "large": dict(
        embed_dim=144,
        depths=(6, 6, 6, 6, 6, 6),
        num_heads=(6, 6, 6, 6, 6, 6),
        split_size=(8, 32),
        expansion_factor=2.0,
    ),
    "xl": dict(
        embed_dim=180,
        depths=(6, 6, 6, 6, 6, 6),
        num_heads=(6, 6, 6, 6, 6, 6),
        split_size=(8, 32),
        expansion_factor=2.0,
    ),
}
