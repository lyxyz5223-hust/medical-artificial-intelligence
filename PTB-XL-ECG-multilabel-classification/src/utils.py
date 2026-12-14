"""Config loading and seeding utilities."""

from __future__ import annotations

import json
import os
import platform
import random
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def set_seed(seed: int = 42) -> None:
    """Seed python, numpy and torch, and prefer deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def describe_environment() -> dict:
    """Capture the software/hardware block that the report must list."""
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "numpy": np.__version__,
    }
    try:
        import sklearn

        info["sklearn"] = sklearn.__version__
    except ImportError:  # pragma: no cover
        info["sklearn"] = None
    try:
        import pandas as pd

        info["pandas"] = pd.__version__
    except ImportError:  # pragma: no cover
        info["pandas"] = None
    try:
        import wfdb

        info["wfdb"] = wfdb.__version__
    except ImportError:  # pragma: no cover
        info["wfdb"] = None
    return info


def save_json(obj: dict, path: str | Path) -> None:
    """Write a dict as indented UTF-8 JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(f"not JSON serialisable: {type(o)}")

    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_default),
                    encoding="utf-8")


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class TrainConfig:
    """All hyperparameters for one experiment run."""

    # identity
    name: str = "resnet1d"
    model: str = "resnet1d"
    experiment_id: str = "E2"

    # data
    data_root: str = "data/ptb_xl_1.0.3"
    drop_unlabelled: bool = True

    # optimisation
    epochs: int = 30
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-2
    scheduler: str = "onecycle"     # onecycle | cosine | none
    warmup_pct: float = 0.1
    grad_clip: float = 0.0
    early_stop_patience: int = 8
    monitor: str = "macro_auroc"

    # loss
    use_pos_weight: bool = False
    label_smoothing: float = 0.0

    # augmentation
    use_augmentation: bool = False
    aug_time_shift: int = 100
    aug_noise_min: float = 0.005
    aug_noise_max: float = 0.02
    aug_scale_min: float = 0.9
    aug_scale_max: float = 1.1
    aug_lead_dropout: float = 0.05

    # runtime
    num_workers: int = 0
    seed: int = 42
    device: str = "auto"
    output_dir: str = "outputs"

    # model-specific overrides forwarded to the constructor
    model_kwargs: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = set(d) - known
        if unknown:
            raise KeyError(f"unknown config keys: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        import yaml

        return cls.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


def resolve_device(spec: str = "auto") -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


class AverageMeter:
    """Running average, used for loss/accuracy logging."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count else 0.0
