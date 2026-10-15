"""``--config file.yaml`` support for argparse CLIs.

YAML keys are argparse destinations (``hr_crop``, ``model_preset``, ...). They
become parser defaults, so anything given on the command line still wins.
Unknown keys are an error, so typos can't be silently ignored.
"""
import argparse
import os


def add_config_arg(ap: argparse.ArgumentParser):
    ap.add_argument("--config", type=str, default=None, help="YAML file of default flag values")


def load_config(path: str) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping of flag names to values")
    return data


def parse_with_config(ap: argparse.ArgumentParser, argv=None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None)
    known, _ = pre.parse_known_args(argv)
    if known.config:
        cfg = load_config(known.config)
        dests = {a.dest for a in ap._actions}
        unknown = sorted(set(cfg) - dests)
        if unknown:
            ap.error(f"{known.config}: unknown keys {unknown}")
        # Required flags satisfied by the config file stop being required.
        for a in ap._actions:
            if a.dest in cfg:
                a.required = False
        ap.set_defaults(**cfg)
    return ap.parse_args(argv)


def save_args(args: argparse.Namespace, path: str):
    """Write the fully resolved flags so a run can be reproduced from its folder."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    try:
        import yaml
    except ImportError:  # pyyaml missing: still record the args, just not as YAML
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(f"{k}: {v!r}\n" for k, v in sorted(vars(args).items()))
        return
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump({k: v for k, v in sorted(vars(args).items())}, f, sort_keys=False)
