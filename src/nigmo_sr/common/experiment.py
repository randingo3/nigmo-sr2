"""Experiment folder setup shared by every trainer."""
import os

from .checkpoint import prepare_exp_dir
from .config import save_args
from .log import log_args, setup_experiment_logging


def start_experiment(args, *, log_name: str = "train.log") -> str:
    """Create ``<out_root>/<exp_name>`` (archiving an old one unless resuming),
    tee console output into it and record the resolved flags in ``args.yaml``."""
    exp_dir = prepare_exp_dir(os.path.join(args.out_root, args.exp_name), resume=getattr(args, "resume", None))
    path = setup_experiment_logging(exp_dir, log_name)
    print(f"[log] saving training output to {path}")
    save_args(args, os.path.join(exp_dir, "args.yaml"))
    log_args(args)
    return exp_dir
