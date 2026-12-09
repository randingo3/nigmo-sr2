"""PLKSR (Partial Large Kernel Super-Resolution) presets."""

PLKSR_PRESETS = {
    "tiny": dict(
        dim=64,
        n_blocks=12,
        kernel_size=13,
        split_ratio=0.25,
        ccm_ratio=2.0,
        use_ea=True,
    ),
    "small": dict(
        dim=64,
        n_blocks=28,
        kernel_size=17,
        split_ratio=0.25,
        ccm_ratio=2.0,
        use_ea=True,
    ),
    "large": dict(
        dim=96,
        n_blocks=28,
        kernel_size=17,
        split_ratio=0.25,
        ccm_ratio=2.0,
        use_ea=True,
    ),
    "xl": dict(
        dim=128,
        n_blocks=28,
        kernel_size=17,
        split_ratio=0.25,
        ccm_ratio=2.0,
        use_ea=True,
    ),
}
