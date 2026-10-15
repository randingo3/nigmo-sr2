"""Dataset folder resolution for local vs Colab runs.

Layout (both hosts): ``<root>/{HR,LR,valHR,valLR}`` where root is
``<data_root>/<dataset>`` locally and ``$NIGMO_COLAB_ROOT`` (default
``/content/dataset``) on Colab.
"""
import os
from dataclasses import dataclass

DEFAULT_COLAB_ROOT = "/content/dataset"


@dataclass(frozen=True)
class DatasetDirs:
    hr: str
    lr: str
    val_hr: str
    val_lr: str


def dataset_root(host: str, data_root: str, dataset: str, colab_root: str = None) -> str:
    if host == "colab":
        return colab_root or os.environ.get("NIGMO_COLAB_ROOT", DEFAULT_COLAB_ROOT)
    if host != "local":
        raise ValueError(f"--host must be 'local' or 'colab', got {host!r}")
    return f"{data_root}/{dataset}"


def dataset_dirs(host: str, data_root: str, dataset: str, colab_root: str = None) -> DatasetDirs:
    root = dataset_root(host, data_root, dataset, colab_root)
    return DatasetDirs(hr=f"{root}/HR", lr=f"{root}/LR", val_hr=f"{root}/valHR", val_lr=f"{root}/valLR")


def add_data_location_args(ap, dataset_required: bool = True):
    """``--host / --data_root / --dataset / --colab_root`` (shared by every trainer)."""
    g = ap.add_argument_group("data location")
    g.add_argument("--host", type=str, default="local", choices=["local", "colab"],
                   help="local: <data_root>/<dataset>/...; colab: $NIGMO_COLAB_ROOT or /content/dataset")
    g.add_argument("--data_root", type=str, default="data")
    g.add_argument("--dataset", type=str, required=dataset_required, help="dataset folder name under --data_root")
    g.add_argument("--colab_root", type=str, default=None, help="override the Colab dataset root")
    return g
