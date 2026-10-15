"""``nigmo-train-sisr <mode> [flags]`` / ``python scripts/train_sisr.py <mode> [flags]``

Modes:
  supervised   paired LR/HR, composite loss only           (was SISR/train_sisr.py)
  gan          paired LR/HR + PatchGAN                     (was SISR/train_sisr_gan.py)
  gan-hronly   HR only, LR synthesized by degradations      (was SISR/train_sisr_gan_hronly.py)

Every mode accepts ``--config file.yaml``; run ``<mode> -h`` for its flags.
"""
import sys

MODES = {
    "supervised": "nigmo_sr.sisr.train.supervised",
    "gan": "nigmo_sr.sisr.train.gan_paired",
    "gan-hronly": "nigmo_sr.sisr.train.gan_hronly",
}


def main(argv=None):
    from ...common.log import ensure_console_safe
    ensure_console_safe()
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in MODES:
        print(__doc__)
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    import importlib
    importlib.import_module(MODES[argv[0]]).main(argv[1:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
