"""Experiment logging: tee everything printed into ``<exp_dir>/<file>``."""
import os
import sys
from datetime import datetime


class TeeLogger:
    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file

    def write(self, data):
        self.stream.write(data)
        self.log_file.write(data)

    def flush(self):
        self.stream.flush()
        self.log_file.flush()

    def isatty(self):
        return getattr(self.stream, "isatty", lambda: False)()


def setup_experiment_logging(exp_dir: str, filename: str = "train.log") -> str:
    """Tee stdout/stderr into ``exp_dir/filename`` (append). Safe to call twice."""
    os.makedirs(exp_dir, exist_ok=True)
    path = os.path.join(exp_dir, filename)
    log_file = open(path, "a", buffering=1, encoding="utf-8")
    out = sys.stdout.stream if isinstance(sys.stdout, TeeLogger) else sys.stdout
    err = sys.stderr.stream if isinstance(sys.stderr, TeeLogger) else sys.stderr
    sys.stdout = TeeLogger(out, log_file)
    sys.stderr = TeeLogger(err, log_file)
    return path


def log(msg: str):
    """Timestamped line (goes to the log file too once logging is set up)."""
    print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | {msg}", flush=True)


def log_args(args):
    log("Args: " + " ".join(f"{k}={v}" for k, v in sorted(vars(args).items())))
