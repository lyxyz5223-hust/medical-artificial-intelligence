"""Dataset, splits, normalisation and augmentation for PTB-XL.

Design constraints from the task book that this module enforces:

* input tensor is ``(12, 1000)``  -- 12 leads, 100 Hz, 10 s;
* normalisation statistics are fitted on the **training split only**;
* the official ``strat_fold`` split is used: folds 1-8 train, 9 val, 10 test;
* no patient may appear in two splits (asserted at runtime);
* the test split is touched only by ``evaluate.py``.

Performance notes
-----------------
``wfdb.rdrecord`` costs ~6.2 ms per record (measured), i.e. ~134 s just to read
the corpus once.  PTB-XL ``records100`` files are all uniform -- 12 channels,
16-bit PCM, gain 1000.0 ADU/mV, 1000 samples -- so the ``.dat`` payload can be
parsed directly as little-endian int16 and divided by the header gain.  That is
0.198 ms per record (31x faster) and bit-identical to wfdb output (max abs diff
0.0 over a 300-record sample).  The parser validates the header first and falls
back to wfdb whenever a file deviates from the standard layout, so correctness
never depends on the fast path.

A whole-corpus int16 memmap (52 MB) is materialised once so epoch iteration is
pure RAM access.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .labels import LABEL_ORDER, NUM_LABELS, build_labels, label_matrix_from_frame

LEAD_NAMES: tuple[str, ...] = (
    # Augmented limb leads use the clinical lower-case "a" prefix (aVR/aVL/aVF),
    # which is how they appear on real ECG printouts and in the PTB-XL headers.
    "I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6",
)

SAMPLING_RATE: int = 100
SIGNAL_LENGTH: int = 1000
NUM_LEADS: int = 12
EXPECTED_GAIN: float = 1000.0
CLIP_MV: float = 10.0

SPLIT_FOLDS: dict[str, tuple[int, ...]] = {
    "train": (1, 2, 3, 4, 5, 6, 7, 8),
    "val": (9,),
    "test": (10,),
}


# ---------------------------------------------------------------------------
# Metadata / labels
# ---------------------------------------------------------------------------


@dataclass
class DatasetBundle:
    """Everything derived from the metadata tables."""

    frame: pd.DataFrame                 # records after unlabelled filtering
    labels: np.ndarray                  # (N, 5) float32 in LABEL_ORDER
    data_root: Path
    paths: dict[int, Path] = field(default_factory=dict)   # ecg_id -> .hea path


def load_metadata(
    data_root: str | Path,
    *,
    drop_unlabelled: bool = True,
    cache_csv: str | Path | None = None,
) -> DatasetBundle:
    """Read the metadata tables and build the label matrix.

    A processed copy is cached so repeated runs skip re-parsing ``scp_codes``
    (a Python-literal column over 21k rows).
    """
    root = Path(data_root)
    db_path = root / "ptbxl_database.csv"
    scp_path = root / "scp_statements.csv"
    if not db_path.exists():
        raise FileNotFoundError(
            f"{db_path} not found -- run scripts/prepare_data.py first"
        )

    cache = Path(cache_csv) if cache_csv else None
    if cache and cache.exists():
        frame = pd.read_csv(cache, index_col="ecg_id")
    else:
        database = pd.read_csv(db_path, index_col="ecg_id")
        scp = pd.read_csv(scp_path, index_col=0)
        frame, _ = build_labels(database, scp, drop_unlabelled=False)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(cache)

    if drop_unlabelled:
        frame = frame[frame["n_labels"] > 0].copy()

    labels = label_matrix_from_frame(frame)
    paths = {int(i): root / f"{p}.hea" for i, p in zip(frame.index, frame["filename_lr"])}
    return DatasetBundle(frame=frame, labels=labels, data_root=root, paths=paths)


def build_splits(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return the row indices of each split from the official ``strat_fold``.

    Asserts that no patient and no record appears in more than one split.
    """
    splits: dict[str, np.ndarray] = {}
    for name, folds in SPLIT_FOLDS.items():
        mask = frame["strat_fold"].isin(folds).to_numpy()
        splits[name] = np.flatnonzero(mask)

    _assert_disjoint(frame, splits)
    return splits


def _assert_disjoint(frame: pd.DataFrame, splits: dict[str, np.ndarray]) -> None:
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ia, ib = set(splits[a].tolist()), set(splits[b].tolist())
            if ia & ib:
                raise AssertionError(f"record overlap between {a} and {b}: {len(ia & ib)}")

            pa = set(frame.iloc[splits[a]]["patient_id"].dropna().tolist())
            pb = set(frame.iloc[splits[b]]["patient_id"].dropna().tolist())
            shared = pa & pb
            if shared:
                raise AssertionError(
                    f"patient leakage between {a} and {b}: {len(shared)} patients"
                )


# ---------------------------------------------------------------------------
# Waveform reading
# ---------------------------------------------------------------------------


def _parse_header_gain(hea_path: Path) -> tuple[int, float] | None:
    """Return ``(n_samples, gain)`` if the header matches the standard layout.

    Returns ``None`` when anything looks non-standard, which sends the caller to
    the wfdb reference reader instead.
    """
    try:
        lines = hea_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    if not lines:
        return None

    first = lines[0].split()
    if len(first) < 4:
        return None
    try:
        n_sig, n_samples = int(first[1]), int(first[3])
    except ValueError:
        return None
    if n_sig != NUM_LEADS or n_samples != SIGNAL_LENGTH:
        return None

    sig_lines = lines[1 : 1 + NUM_LEADS]
    if len(sig_lines) != NUM_LEADS:
        return None

    gains: list[float] = []
    for line in sig_lines:
        parts = line.split()
        if len(parts) < 3 or parts[1] != "16":
            return None
        fmt = parts[2]                      # e.g. "1000.0(0)/mV"
        gain_str = fmt.split("(")[0].split("/")[0]
        try:
            gain = float(gain_str)
        except ValueError:
            return None
        if gain <= 0:
            return None
        gains.append(gain)

    if len(set(gains)) != 1:
        return None
    return n_samples, gains[0]


def read_record(hea_path: Path) -> np.ndarray:
    """Read one WFDB record as ``(12, 1000)`` float32 in mV.

    Uses a validated direct ``.dat`` parse (31x faster than wfdb) and falls back
    to ``wfdb.rdrecord`` for any record whose header is non-standard.
    """
    hea_path = Path(hea_path)
    parsed = _parse_header_gain(hea_path)
    if parsed is not None:
        n_samples, gain = parsed
        dat_path = hea_path.with_suffix(".dat")
        try:
            raw = np.fromfile(dat_path, dtype="<i2")
        except OSError:
            raw = np.empty(0, dtype="<i2")
        if raw.size == n_samples * NUM_LEADS:
            sig = raw.reshape(n_samples, NUM_LEADS).astype(np.float32) / np.float32(gain)
            return np.ascontiguousarray(sig.T)   # (12, 1000)

    import wfdb

    reader = getattr(wfdb, "rdrecord", None)
    if reader is None:  # pragma: no cover - very old wfdb
        reader = wfdb.read_record
    rec = reader(str(hea_path.with_suffix("")), physical=True)
    sig = np.asarray(rec.p_signal, dtype=np.float32)
    if sig.shape != (SIGNAL_LENGTH, NUM_LEADS):
        raise ValueError(f"unexpected shape {sig.shape} for {hea_path}")
    return np.ascontiguousarray(sig.T)


def clip_outliers(signal: np.ndarray, limit: float = CLIP_MV) -> np.ndarray:
    """Clip electrode-detachment spikes to +-10 mV."""
    return np.clip(signal, -limit, limit)


# ---------------------------------------------------------------------------
# Whole-corpus cache (int16 memmap)
# ---------------------------------------------------------------------------


def cache_paths(cache_dir: str | Path) -> tuple[Path, Path]:
    d = Path(cache_dir)
    return d / "signals_i16.npy", d / "signals_index.json"


def build_signal_cache(
    bundle: DatasetBundle,
    cache_dir: str | Path,
    *,
    force: bool = False,
) -> np.ndarray:
    """Materialise the whole corpus as an int16 memmap ``(N, 12, 1000)``.

    Values are ``round(mV * 1000)``, i.e. the original ADU, so the cache is
    lossless with respect to the source.  Returns the memmap opened read-only.
    """
    npy_path, index_path = cache_paths(cache_dir)
    ids = bundle.frame.index.to_numpy(dtype=np.int64)

    if not force and npy_path.exists() and index_path.exists():
        meta = json.loads(index_path.read_text(encoding="utf-8"))
        if (
            meta.get("n") == int(len(ids))
            and meta.get("shape") == [len(ids), NUM_LEADS, SIGNAL_LENGTH]
            and meta.get("gains") == 1000
            and np.array_equal(np.asarray(meta.get("ids", []), dtype=np.int64), ids)
        ):
            return np.load(npy_path, mmap_mode="r")

    npy_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = npy_path.with_suffix(".npy.tmp")
    arr = np.lib.format.open_memmap(
        tmp, mode="w+", dtype=np.int16, shape=(len(ids), NUM_LEADS, SIGNAL_LENGTH)
    )

    for row, ecg_id in enumerate(ids):
        sig = read_record(bundle.paths[int(ecg_id)])
        arr[row] = np.clip(np.rint(sig * 1000.0), -32768, 32767).astype(np.int16)
        if (row + 1) % 4000 == 0:
            print(f"      cached {row + 1}/{len(ids)} records", flush=True)

    arr.flush()
    del arr
    os.replace(tmp, npy_path)
    index_path.write_text(
        json.dumps(
            {"n": int(len(ids)), "shape": [len(ids), NUM_LEADS, SIGNAL_LENGTH],
             "gains": 1000, "ids": ids.tolist()},
        ),
        encoding="utf-8",
    )
    return np.load(npy_path, mmap_mode="r")


class SignalStore:
    """Random access to cached waveforms, returned as float32 mV."""

    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    def __len__(self) -> int:
        return int(self.array.shape[0])

    def __getitem__(self, row: int) -> np.ndarray:
        return self.array[int(row)].astype(np.float32) / 1000.0


# ---------------------------------------------------------------------------
# Normalisation -- fitted on train only
# ---------------------------------------------------------------------------


@dataclass
class Normalizer:
    """Per-lead mean/std applied after per-record median centring.

    ``fit`` must only ever receive training data.  ``tests/test_no_leakage.py``
    guards the API contract.
    """

    mean: np.ndarray  # (12,)
    std: np.ndarray   # (12,)

    def transform(self, signal: np.ndarray) -> np.ndarray:
        centred = signal - np.median(signal, axis=1, keepdims=True)
        return (centred - self.mean[:, None]) / self.std[:, None]

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Normalizer":
        return cls(mean=np.asarray(d["mean"], dtype=np.float32),
                   std=np.asarray(d["std"], dtype=np.float32))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Normalizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def fit_normalizer(
    store: SignalStore,
    split_indices: np.ndarray,
    *,
    max_records: int | None = 6000,
    seed: int = 42,
) -> Normalizer:
    """Estimate per-lead mean/std over the **training split only**.

    Median centring happens per record first, so these statistics describe the
    centred distribution.  ``max_records`` subsamples for speed, drawing only
    from the supplied (training) indices.
    """
    idx = np.asarray(split_indices)
    if max_records is not None and idx.size > max_records:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(idx, size=max_records, replace=False))

    sums = np.zeros(NUM_LEADS, dtype=np.float64)
    sq_sums = np.zeros(NUM_LEADS, dtype=np.float64)
    count = 0

    for row in idx:
        sig = clip_outliers(store[int(row)])
        centred = sig - np.median(sig, axis=1, keepdims=True)
        sums += centred.sum(axis=1)
        sq_sums += (centred ** 2).sum(axis=1)
        count += centred.shape[1]

    mean = sums / count
    var = sq_sums / count - mean**2
    std = np.sqrt(np.maximum(var, 1e-8)).astype(np.float32)
    return Normalizer(mean=mean.astype(np.float32), std=std)


# ---------------------------------------------------------------------------
# Augmentation (train only)
# ---------------------------------------------------------------------------


@dataclass
class AugmentConfig:
    """Augmentations that preserve ECG morphology.

    Deliberately excluded: random crop+resample (destroys QRS width and heart
    rate) and aggressive band-pass filtering (at 100 Hz the Nyquist limit is
    50 Hz, so a 40 Hz cutoff leaves almost no usable margin).
    """

    time_shift: int = 100                          # +-100 samples = +-1 s
    noise_std: tuple[float, float] = (0.005, 0.02)  # mV
    scale_range: tuple[float, float] = (0.9, 1.1)
    lead_dropout_p: float = 0.05
    enabled: bool = True


def augment(signal: np.ndarray, rng: np.random.Generator, cfg: AugmentConfig) -> np.ndarray:
    """Apply the training-time augmentations to a copy of ``signal``."""
    if not cfg.enabled:
        return signal
    out = signal.copy()

    if cfg.time_shift > 0:
        shift = int(rng.integers(-cfg.time_shift, cfg.time_shift + 1))
        if shift:
            out = np.roll(out, shift, axis=1)

    if cfg.scale_range != (1.0, 1.0):
        out = out * rng.uniform(*cfg.scale_range)

    if cfg.noise_std[1] > 0:
        sigma = rng.uniform(*cfg.noise_std)
        out = out + rng.normal(0.0, sigma, size=out.shape).astype(np.float32)

    if cfg.lead_dropout_p > 0:
        drop = rng.random(out.shape[0]) < cfg.lead_dropout_p
        if drop.any():
            out[drop, :] = 0.0

    return np.ascontiguousarray(out, dtype=np.float32)


# ---------------------------------------------------------------------------
# Torch dataset
# ---------------------------------------------------------------------------


class PTBXLDataset(Dataset):
    """Yields ``(signal, label)`` with ``signal`` shaped ``(12, 1000)``."""

    def __init__(
        self,
        store: SignalStore,
        labels: np.ndarray,
        indices: np.ndarray,
        normalizer: Normalizer,
        *,
        augment_cfg: AugmentConfig | None = None,
        seed: int = 42,
    ) -> None:
        self.store = store
        self.labels = labels
        self.indices = np.asarray(indices)
        self.normalizer = normalizer
        self.augment_cfg = augment_cfg
        self.seed = seed
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Change the augmentation RNG stream each epoch."""
        self._epoch = epoch

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = int(self.indices[i])
        sig = clip_outliers(self.store[row])
        if self.augment_cfg is not None and self.augment_cfg.enabled:
            rng = np.random.default_rng(self.seed + self._epoch * 100_003 + row)
            sig = augment(sig, rng, self.augment_cfg)
        sig = self.normalizer.transform(sig)
        # Explicit copy: memmap-backed slices are read-only and torch.from_numpy
        # warns (and risks undefined behaviour) on non-writable buffers.
        x = torch.from_numpy(np.ascontiguousarray(sig, dtype=np.float32))
        y = torch.from_numpy(np.ascontiguousarray(self.labels[row], dtype=np.float32))
        return x, y


def make_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    seed: int = 42,
    drop_last: bool = False,
) -> DataLoader:
    """DataLoader with deterministic worker seeding and worker persistence."""

    def worker_init_fn(worker_id: int) -> None:
        np.random.seed(seed + worker_id)
        torch.manual_seed(seed + worker_id)

    gen = torch.Generator()
    gen.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        worker_init_fn=worker_init_fn,
        generator=gen,
        persistent_workers=num_workers > 0,
        pin_memory=torch.cuda.is_available(),
    )


def class_pos_weight(labels: np.ndarray) -> torch.Tensor:
    """``negatives / positives`` per label, from the rows passed in (train only)."""
    pos = labels.sum(axis=0)
    neg = labels.shape[0] - pos
    w = neg / np.maximum(pos, 1.0)
    return torch.tensor(w, dtype=torch.float32)
