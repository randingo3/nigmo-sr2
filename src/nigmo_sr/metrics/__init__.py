from .fidelity import psnr, ssim, to_y

__all__ = ["psnr", "ssim", "to_y", "LPIPSWrapper"]


def __getattr__(name):
    # LPIPS pulls in VGG/lpips lazily; only import it when asked for.
    if name == "LPIPSWrapper":
        from .lpips import LPIPSWrapper
        return LPIPSWrapper
    raise AttributeError(name)
