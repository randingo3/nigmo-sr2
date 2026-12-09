from .patch import PatchDiscriminator, make_temporal_discriminator, snconv
from .unet import UNetDiscriminatorSN


def build_discriminator(kind: str = "patch", *, in_ch: int = 3, base: int = 64,
                        n_layers: int = 4, spectral: bool = True):
    """Build either the legacy PatchDiscriminator or Real-ESRGAN UNetDiscriminatorSN."""
    kind = (kind or "patch").lower()
    if kind == "patch":
        return PatchDiscriminator(in_ch=in_ch, base=base, n_layers=n_layers, spectral=spectral)
    if kind == "unet":
        return UNetDiscriminatorSN(in_ch=in_ch, base=base, spectral=spectral)
    raise ValueError(f"Unknown discriminator type {kind!r} (expected 'patch' or 'unet')")


__all__ = [
    "PatchDiscriminator",
    "UNetDiscriminatorSN",
    "build_discriminator",
    "make_temporal_discriminator",
    "snconv",
]
