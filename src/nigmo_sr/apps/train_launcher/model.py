"""Training Launcher logic (no Tk): trainers, their flags, and the command line.

The form is built from each trainer's real argparse parser (``sisr/train/parsers.py``,
``vsr/train/args.py``), so a new flag shows up here without touching the launcher,
and the command is checked by the same parser (and validation) the trainer uses.
Nothing here imports torch.
"""
import argparse
import ast
import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ...common.config import load_config, parse_with_config
from ...sisr.train.parsers import build_gan_hronly_parser, build_gan_paired_parser, build_supervised_parser
from ...vsr.train.args import build_basicvsrpp_parser, build_gan_parser, validate_gan_args

REPO_ROOT = Path(__file__).resolve().parents[4]
COLAB_REPO = "/content/nigmo-sr"
SHELLS = ("powershell", "cmd", "bash")


@dataclass(frozen=True)
class Trainer:
    key: str
    label: str
    family: str                       # "sisr" | "vsr" (also the configs/ subfolder)
    mode: str                         # first CLI argument
    script: str                       # relative to the repo root
    build_parser: Callable[[], argparse.ArgumentParser]
    validate: Optional[Callable] = None


TRAINERS: List[Trainer] = [
    Trainer("sisr-supervised", "SISR · supervised (paired LR/HR)", "sisr", "supervised",
            "scripts/train_sisr.py", build_supervised_parser),
    Trainer("sisr-gan", "SISR · GAN (paired LR/HR)", "sisr", "gan", "scripts/train_sisr.py", build_gan_paired_parser),
    Trainer("sisr-gan-hronly", "SISR · GAN (HR-only, synthesized LR)", "sisr", "gan-hronly",
            "scripts/train_sisr.py", build_gan_hronly_parser),
    Trainer("vsr-gan", "VSR · GAN (VSRNet / PropVSR / causal)", "vsr", "gan", "scripts/train_vsr.py",
            build_gan_parser, validate_gan_args),
    Trainer("vsr-basicvsrpp", "VSR · BasicVSR++", "vsr", "basicvsrpp", "scripts/train_vsr.py", build_basicvsrpp_parser),
]
TRAINERS_BY_KEY = {t.key: t for t in TRAINERS}

_FILE_FLAGS = {"pretrained", "resume", "spynet_weights"}
_DIR_FLAGS = {"data_root", "out_root", "colab_root"}
_SKIP = {"help", "config"}


@dataclass
class Field:
    dest: str
    flag: str                          # preferred option string, e.g. "--exp_name"
    kind: str                          # "flag" | "choice" | "int" | "float" | "str"
    default: object
    group: str
    help: str = ""
    choices: Tuple = ()
    required: bool = False
    browse: str = ""                   # "file" | "dir" | ""
    aliases: Tuple[str, ...] = field(default_factory=tuple)

    def parse(self, text):
        """Typed value of the text in the form (raises ValueError when invalid)."""
        if self.kind == "flag":
            return bool(text)
        text = str(text).strip()
        if text == "":
            return None
        if self.kind == "int":
            try:
                return int(text)
            except ValueError:
                raise ValueError("must be a whole number") from None
        if self.kind == "float":
            try:
                return float(text)
            except ValueError:
                raise ValueError("must be a number (e.g. 0.5 or 2e-4)") from None
        if self.kind == "choice":
            for c in self.choices:
                if str(c) == text:
                    return c
            raise ValueError(f"must be one of {', '.join(map(str, self.choices))}")
        return text

    def show(self, value) -> str:
        """Form text for a value."""
        if self.kind == "flag":
            return bool(value)
        return "" if value is None else str(value)


def fields_for(parser: argparse.ArgumentParser) -> List[Field]:
    """Form fields for every visible option of ``parser``, in parser order, with their group."""
    group_of = {}
    for g in parser._action_groups:
        title = g.title if g.title not in ("options", "optional arguments", "positional arguments") else "general"
        for a in g._group_actions:
            group_of[a.dest] = title
    out = []
    for a in parser._actions:
        if a.dest in _SKIP or a.help == argparse.SUPPRESS or not a.option_strings:
            continue
        longs = [s for s in a.option_strings if s.startswith("--")]
        flag = next((s for s in longs if s[2:] == a.dest), longs[0] if longs else a.option_strings[0])
        if isinstance(a, argparse._StoreTrueAction):
            kind = "flag"
        elif a.choices:
            kind = "choice"
        elif a.type is int:
            kind = "int"
        elif a.type is float:
            kind = "float"
        else:
            kind = "str"
        browse = "file" if a.dest in _FILE_FLAGS else "dir" if a.dest in _DIR_FLAGS else ""
        out.append(Field(a.dest, flag, kind, a.default, group_of.get(a.dest, "general"), a.help or "",
                         tuple(a.choices or ()), bool(a.required), browse,
                         tuple(s for s in a.option_strings if s != flag)))
    return out


# --------------------------------------------------------------------------- configs
def config_files(family: str) -> List[str]:
    """``configs/<family>/*.yaml`` as repo-relative paths with forward slashes."""
    folder = REPO_ROOT / "configs" / family
    if not folder.is_dir():
        return []
    return sorted(f"configs/{family}/{p.name}" for p in folder.glob("*.y*ml"))


def compatible_configs(trainer: Trainer) -> List[str]:
    """Configs whose keys all exist in this trainer's parser."""
    dests = {a.dest for a in trainer.build_parser()._actions}
    ok = []
    for rel in config_files(trainer.family):
        try:
            if set(load_config(str(REPO_ROOT / rel))) <= dests:
                ok.append(rel)
        except Exception:
            continue
    return ok


def effective_defaults(trainer: Trainer, config: Optional[str]) -> Dict[str, object]:
    """Parser defaults with the config file's values applied (what the trainer would use)."""
    defaults = {f.dest: f.default for f in fields_for(trainer.build_parser())}
    if config:
        defaults.update(load_config(str(_abs(config))))
    return defaults


def _abs(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


# --------------------------------------------------------------------------- command
def build_argv(trainer: Trainer, values: Dict[str, object], *, config: Optional[str] = None,
               target: str = "local", include_unchanged: bool = False) -> List[str]:
    """Arguments after the script: ``[mode, --config X, --flag value, ...]``.

    ``values`` are typed (see ``Field.parse``); a flag is written when it differs from the
    effective default (parser + config), when it's required, or with ``include_unchanged``.
    On Colab ``--host colab`` is always written.
    """
    argv = [trainer.mode]
    if config:
        argv += ["--config", config.replace("\\", "/")]
    defaults = effective_defaults(trainer, config)
    from_config = set(load_config(str(_abs(config)))) if config else set()
    for f in fields_for(trainer.build_parser()):
        value = values.get(f.dest, defaults.get(f.dest))
        if f.dest == "host":
            value = "colab" if target == "colab" else value
        changed = _differs(value, defaults.get(f.dest))
        forced = (f.dest == "host" and target == "colab") or (f.required and f.dest not in from_config)
        if not (changed or forced or include_unchanged):
            continue
        if f.kind == "flag":
            if value:
                argv.append(f.flag)
        elif value is not None and value != "":
            argv += [f.flag, str(value)]
    return argv


def flags_stuck_on(trainer: Trainer, values: Dict[str, object], config: Optional[str]) -> List[str]:
    """On/off flags the config switches on but the form switches off: a command line can't
    express that (argparse store_true flags can only turn things on)."""
    defaults = effective_defaults(trainer, config)
    return [f.dest for f in fields_for(trainer.build_parser())
            if f.kind == "flag" and defaults.get(f.dest) and f.dest in values and not values[f.dest]]


def _differs(a, b) -> bool:
    if a in ("", None) and b in ("", None):
        return False
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) > 1e-12 * max(1.0, abs(float(b)))
        except (TypeError, ValueError):
            return True
    return a != b


class ArgError(Exception):
    pass


def check(trainer: Trainer, argv: Sequence[str]) -> Optional[str]:
    """Run the trainer's own parser (and validation) on ``argv``: None if fine, else the error."""
    args = list(argv[1:])
    if "--config" in args:  # resolve the repo-relative config for the check
        i = args.index("--config") + 1
        if i < len(args):
            args[i] = str(_abs(args[i]))
    ap = trainer.build_parser()

    def error(message):
        raise ArgError(message)

    ap.error = error
    try:
        ns = parse_with_config(ap, args)
        if trainer.validate is not None:
            trainer.validate(ap, ns)
    except ArgError as exc:
        return str(exc)
    except FileNotFoundError as exc:
        return f"config not found: {exc.filename}"
    except ImportError as exc:
        return f"cannot check: {exc}"
    except Exception as exc:  # pragma: no cover - defensive (bad YAML etc.)
        return f"{type(exc).__name__}: {exc}"
    return None


def _quote(arg: str, shell: str) -> str:
    if shell == "bash":
        return shlex.quote(arg)
    safe = all(c.isalnum() or c in "-_./:=,+\\@" for c in arg) and arg != ""
    if safe:
        return arg
    if shell == "powershell":
        return "'" + arg.replace("'", "''") + "'"
    return '"' + arg.replace('"', '""') + '"'      # cmd


def format_command(trainer: Trainer, argv: Sequence[str], *, target: str = "local", shell: str = "powershell",
                   python: str = "python", multiline: bool = True, cd: bool = True,
                   repo: Optional[str] = None) -> str:
    """The text to paste: a local shell command, or a Colab cell."""
    if target == "colab":
        repo = repo or COLAB_REPO
        parts = [_quote(a, "bash") for a in argv]
        if multiline:
            body = f"python -u {trainer.script} {parts[0]}" + "".join(_join_pairs(parts[1:], " \\\n  "))
            return f"%%bash\ncd {shlex.quote(repo)}\n{body}\n"
        return f"%cd {repo}\n!python {trainer.script} " + " ".join(parts) + "\n"
    script = trainer.script.replace("/", "\\") if shell in ("powershell", "cmd") else trainer.script
    parts = [_quote(a, shell) for a in argv]
    head = f"{_quote(python, shell) if python != 'python' else python} {script} {parts[0]}"
    cont = {"powershell": " `\n  ", "cmd": " ^\n  ", "bash": " \\\n  "}[shell]
    cmd = head + ("".join(_join_pairs(parts[1:], cont)) if multiline else " " + " ".join(parts[1:]))
    if not cd:
        return cmd.rstrip() + "\n"
    repo = repo or str(REPO_ROOT)
    cd_line = {"powershell": f"cd {_quote(repo, 'powershell')}", "cmd": f'cd /d "{repo}"',
               "bash": f"cd {shlex.quote(repo)}"}[shell]
    return f"{cd_line}\n{cmd.rstrip()}\n"


def _join_pairs(parts: Sequence[str], sep: str) -> List[str]:
    """Each ``--flag value`` (or bare ``--flag``) as one chunk prefixed by ``sep``."""
    out, i = [], 0
    while i < len(parts):
        if i + 1 < len(parts) and not parts[i + 1].startswith("--"):
            out.append(f"{sep}{parts[i]} {parts[i + 1]}")
            i += 2
        else:
            out.append(f"{sep}{parts[i]}")
            i += 1
    return out


def one_line(trainer: Trainer, argv: Sequence[str], shell: str, python: str = "python") -> str:
    """Single-line command for running in a new terminal (no cd: the process starts in the repo)."""
    return format_command(trainer, argv, shell=shell, python=python, multiline=False, cd=False).strip()


def config_yaml(trainer: Trainer, values: Dict[str, object], base_config: Optional[str] = None) -> Dict[str, object]:
    """Values worth saving as a ``--config`` file: everything that differs from the parser
    defaults (so the base config's own values are kept), minus the run-specific ``host``."""
    parser_defaults = {f.dest: f.default for f in fields_for(trainer.build_parser())}
    merged = effective_defaults(trainer, base_config)
    merged.update({k: v for k, v in values.items() if v is not None or k in merged})
    return {k: v for k, v in merged.items()
            if k in parser_defaults and k != "host" and _differs(v, parser_defaults[k])}


def dataset_folders(data_root: str) -> List[str]:
    """Subfolders of the local data root (for the dataset dropdown)."""
    root = _abs(data_root or "data")
    try:
        return sorted(p.name for p in root.iterdir() if p.is_dir())
    except OSError:
        return []


def degrade_presets(family: str) -> List[str]:
    """Training degradation preset names (for --degrade_preset), read from the preset file
    itself so the launcher doesn't import the degradation code (numpy, Pillow)."""
    path = Path(__file__).resolve().parents[2] / family / "degradation" / "presets" / "training.py"
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PRESETS" for t in node.targets):
                return sorted(ast.literal_eval(node.value))
    except (OSError, SyntaxError, ValueError):
        pass
    return []


def state_path() -> str:
    return os.path.join(os.path.expanduser("~"), ".nigmo_sr", "train_launcher.json")
