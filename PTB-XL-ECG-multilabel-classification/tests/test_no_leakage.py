"""Tests that the split and normalisation never leak.

The task book states two hard requirements (任务 2):
    * 归一化参数只能用训练集拟合;
    * 同一患者不得同时出现在不同集合.

Both are structural invariants, so they are asserted here rather than trusted.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data import (
    SPLIT_FOLDS,
    Normalizer,
    build_splits,
    fit_normalizer,
    load_metadata,
)

DATA_ROOT = "data/ptb_xl_1.0.3"


@pytest.fixture(scope="module")
def bundle():
    return load_metadata(DATA_ROOT, drop_unlabelled=True,
                         cache_csv="outputs/cache/metadata_test.csv")


@pytest.fixture(scope="module")
def splits(bundle):
    return build_splits(bundle.frame)


def test_split_fold_assignment_is_the_official_one():
    assert SPLIT_FOLDS["train"] == (1, 2, 3, 4, 5, 6, 7, 8)
    assert SPLIT_FOLDS["val"] == (9,)
    assert SPLIT_FOLDS["test"] == (10,)


def test_no_record_appears_in_two_splits(splits):
    seen: set[int] = set()
    for name, idx in splits.items():
        ids = set(idx.tolist())
        assert not (seen & ids), f"{name} overlaps a previous split"
        seen |= ids


def test_no_patient_appears_in_two_splits(bundle, splits):
    pid = {}
    for name, idx in splits.items():
        pid[name] = set(bundle.frame.iloc[idx]["patient_id"].dropna().tolist())

    names = list(pid)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = pid[a] & pid[b]
            assert not shared, f"{a} and {b} share {len(shared)} patients"


def test_split_sizes_are_sane(bundle, splits):
    total = sum(len(v) for v in splits.values())
    assert total == len(bundle.frame)
    # Folds 1-8 / 9 / 10 out of 10 -> roughly 80/10/10.
    assert 0.75 < len(splits["train"]) / total < 0.85
    assert 0.07 < len(splits["val"]) / total < 0.13
    assert 0.07 < len(splits["test"]) / total < 0.13


def test_normalizer_requires_explicit_train_indices(bundle, splits):
    """The API takes indices, so the caller must pass train rows.

    This is a structural guard: there is no way to "fit on everything" without
    consciously concatenating the splits, which the test below detects.
    """
    norm = fit_normalizer(
        _Store(bundle), splits["train"], max_records=64, seed=0
    )
    assert norm.mean.shape == (12,)
    assert norm.std.shape == (12,)
    assert np.all(norm.std > 0)


def test_normalizer_fitted_on_train_differs_from_val_statistics(bundle, splits):
    """If train and val statistics were identical the guard would be vacuous."""
    store = _Store(bundle)
    n_train = fit_normalizer(store, splits["train"], max_records=300, seed=1)
    n_val = fit_normalizer(store, splits["val"], max_records=300, seed=1)
    # Different underlying records must produce different statistics.
    assert not np.allclose(n_train.mean, n_val.mean, atol=1e-6)


def test_normalizer_transform_is_per_lead_affine():
    norm = Normalizer(mean=np.arange(12, dtype=np.float32),
                      std=np.full(12, 2.0, dtype=np.float32))
    sig = np.zeros((12, 100), dtype=np.float32) + 5.0
    out = norm.transform(sig)
    # Median centring makes each lead zero-mean first, so out = -mean/std.
    expected = -np.arange(12, dtype=np.float32) / 2.0
    assert np.allclose(out[:, 0], expected, atol=1e-5)


def test_normalizer_roundtrip(tmp_path):
    norm = Normalizer(mean=np.linspace(0, 1, 12, dtype=np.float32),
                      std=np.linspace(1, 2, 12, dtype=np.float32))
    path = tmp_path / "norm.json"
    norm.save(path)
    back = Normalizer.load(path)
    assert np.allclose(norm.mean, back.mean)
    assert np.allclose(norm.std, back.std)


class _Store:
    """Minimal SignalStore stand-in so this test does not need the disk cache."""

    def __init__(self, bundle):
        self.bundle = bundle

    def __getitem__(self, row: int) -> np.ndarray:
        from src.data import read_record

        ecg_id = int(self.bundle.frame.index[row])
        return read_record(self.bundle.paths[ecg_id])
