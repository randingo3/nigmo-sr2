"""Experiment logging: tee everything printed into ``<exp_dir>/<file>``."""
import os
import sys
from datetime import datetime


def ensure_console_safe():
    """Never crash on a character the console encoding can't represent
    (e.g. cp1252 when output is redirected on Windows)."""
    for stream in (sys.stdout, sys.stderr):
        inner = getattr(stream, "stream", stream)
        if hasattr(inner, "reconfigure"):
            try:
                inner.reconfigure(errors="backslashreplace")
            except Exception:
                pass


class TeeLogger:
    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file

    def write(self, data):
        try:
            self.stream.write(data)
        except UnicodeEncodeError:
            enc = getattr(self.stream, "encoding", None) or "ascii"
            self.stream.write(data.encode(enc, "backslashreplace").decode(enc))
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
