"""``nigmo-train-vsr <mode> [flags]`` / ``python scripts/train_vsr.py <mode> [flags]``

Modes:
  gan          VSRNet / PropVSR / PropVSR+causal GAN training   (was VSR/train_vsr_gan.py)
  basicvsrpp   BasicVSR++ Charbonnier training                  (was VSR/train_basicvsrpp.py)

Every mode accepts ``--config file.yaml``; run ``<mode> -h`` for its flags.
"""
import importlib
import sys

MODES = {
    "gan": "nigmo_sr.vsr.train.gan",
    "basicvsrpp": "nigmo_sr.vsr.train.basicvsrpp",
}


def main(argv=None):
    from ...common.log import ensure_console_safe
    ensure_console_safe()
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in MODES:
        print(__doc__)
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    importlib.import_module(MODES[argv[0]]).main(argv[1:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
