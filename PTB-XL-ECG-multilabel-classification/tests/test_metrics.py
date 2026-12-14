"""Tests for the metric implementations.

The task book weights "指标实现" at 10 points, so these tests pin the exact
definition of every reported number against hand-computed cases and against
sklearn's own reference implementations.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import f1_score, roc_auc_score

from src.labels import LABEL_ORDER, NUM_LABELS
from src.metrics import (
    aggregate_metrics,
    per_label_confusion,
    per_label_metrics,
    tune_global_threshold,
    tune_thresholds_per_label,
)


def _toy():
    """A tiny, fully hand-checkable 2-label-style problem on all five columns."""
    y_true = np.array(
        [
            [1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 0, 1, 1, 0],
            [0, 0, 0, 1, 1],
            [0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0],
            [1, 0, 1, 0, 1],
        ],
        dtype=np.float32,
    )
    rng = np.random.default_rng(0)
    y_prob = np.clip(y_true * 0.6 + rng.random(y_true.shape) * 0.4, 0, 1).astype(np.float32)
    return y_true, y_prob


def test_per_label_returns_five_rows_in_order():
    y_true, y_prob = _toy()
    rows = per_label_metrics(y_true, y_prob, 0.5)
    assert [r.label for r in rows] == list(LABEL_ORDER)
    assert all(0.0 <= r.f1 <= 1.0 for r in rows)


def test_auroc_matches_sklearn():
    y_true, y_prob = _toy()
    rows = per_label_metrics(y_true, y_prob, 0.5)
    for i, r in enumerate(rows):
        expected = roc_auc_score(y_true[:, i], y_prob[:, i])
        assert r.auroc == pytest.approx(expected, abs=1e-9)


def test_f1_matches_sklearn_at_threshold():
    y_true, y_prob = _toy()
    rows = per_label_metrics(y_true, y_prob, 0.35)
    for i, r in enumerate(rows):
        yhat = (y_prob[:, i] >= 0.35).astype(int)
        expected = f1_score(y_true[:, i], yhat, zero_division=0)
        assert r.f1 == pytest.approx(expected, abs=1e-9)
        assert r.threshold == pytest.approx(0.35)


def test_per_label_thresholds_are_honoured():
    y_true, y_prob = _toy()
    thrs = np.array([0.1, 0.2, 0.3, 0.4, 0.9], dtype=float)
    rows = per_label_metrics(y_true, y_prob, thrs)
    for i, r in enumerate(rows):
        assert r.threshold == pytest.approx(thrs[i])


def test_macro_is_mean_of_per_label():
    y_true, y_prob = _toy()
    agg = aggregate_metrics(y_true, y_prob, 0.5)
    assert agg.macro_auroc == pytest.approx(np.mean([m.auroc for m in agg.per_label]))
    assert agg.macro_f1 == pytest.approx(np.mean([m.f1 for m in agg.per_label]))
    assert agg.macro_precision == pytest.approx(
        np.mean([m.precision for m in agg.per_label])
    )


def test_micro_f1_matches_sklearn_pooled():
    y_true, y_prob = _toy()
    agg = aggregate_metrics(y_true, y_prob, 0.5)
    yhat = (y_prob >= 0.5).astype(int)
    expected = f1_score(y_true, yhat, average="micro", zero_division=0)
    assert agg.micro_f1 == pytest.approx(expected, abs=1e-9)


def test_micro_auroc_matches_sklearn_pooled():
    y_true, y_prob = _toy()
    agg = aggregate_metrics(y_true, y_prob, 0.5)
    expected = roc_auc_score(y_true.ravel(), y_prob.ravel())
    assert agg.micro_auroc == pytest.approx(expected, abs=1e-9)


def test_single_class_label_yields_nan_not_crash():
    y_true = np.zeros((4, NUM_LABELS), dtype=np.float32)
    y_true[:2, 0] = 1.0        # NORM has both classes -> AUROC defined
    y_true[:, 1] = 1.0         # MI is all-positive  -> AUROC undefined
                               # STTC/CD/HYP all-negative -> undefined
    y_prob = np.full((4, NUM_LABELS), 0.7, dtype=np.float32)

    rows = per_label_metrics(y_true, y_prob, 0.5)

    # AUROC is undefined with a single class present.
    assert np.isnan(rows[1].auroc)
    assert np.isnan(rows[2].auroc)
    # But an all-positive label still has a well-defined precision/recall point
    # mass at 1.0, so AUPRC is legitimately 1.0 rather than NaN.
    assert rows[1].auprc == pytest.approx(1.0)
    # An all-negative label has no positives at all -> AUPRC is undefined.
    assert np.isnan(rows[2].auprc)
    assert np.isfinite(rows[0].auroc)

    # Macro aggregation must skip the NaNs, not propagate them.
    agg = aggregate_metrics(y_true, y_prob, 0.5)
    assert np.isfinite(agg.macro_auroc)
    assert agg.macro_auroc == pytest.approx(rows[0].auroc)


def test_macro_is_nan_when_no_label_has_two_classes():
    """A degenerate result must be explicitly NaN, never silently 0 or 0.5."""
    y_true = np.zeros((4, NUM_LABELS), dtype=np.float32)
    y_prob = np.full((4, NUM_LABELS), 0.7, dtype=np.float32)
    agg = aggregate_metrics(y_true, y_prob, 0.5)
    assert np.isnan(agg.macro_auroc)


def test_threshold_tuning_returns_five_thresholds():
    y_true, y_prob = _toy()
    thrs = tune_thresholds_per_label(y_true, y_prob)
    assert thrs.shape == (NUM_LABELS,)
    assert np.all((thrs >= 0.01) & (thrs <= 0.99))


def test_threshold_tuning_improves_or_matches_fixed_half():
    rng = np.random.default_rng(7)
    y_true = (rng.random((400, NUM_LABELS)) < 0.3).astype(np.float32)
    y_prob = np.clip(y_true * 0.4 + rng.random((400, NUM_LABELS)) * 0.7, 0, 1).astype(np.float32)

    thrs = tune_thresholds_per_label(y_true, y_prob)
    tuned = aggregate_metrics(y_true, y_prob, thrs).macro_f1
    fixed = aggregate_metrics(y_true, y_prob, 0.5).macro_f1
    assert tuned >= fixed - 1e-9


def test_global_threshold_is_scalar_in_range():
    y_true, y_prob = _toy()
    t = tune_global_threshold(y_true, y_prob)
    assert isinstance(t, float)
    assert 0.0 < t < 1.0


def test_confusion_matrices_shape_and_totals():
    y_true, y_prob = _toy()
    cms = per_label_confusion(y_true, y_prob, 0.5)
    assert set(cms) == set(LABEL_ORDER)
    for name, cm in cms.items():
        assert cm.shape == (2, 2)
        assert int(cm.sum()) == y_true.shape[0], name


def test_confusion_four_quadrants_hand_computed():
    y_true = np.array([[1, 1, 0, 0, 0], [1, 0, 0, 0, 0],
                       [0, 0, 0, 0, 0], [0, 1, 1, 1, 1]], dtype=np.float32)
    y_prob = np.array([[0.9, 0.2, 0.0, 0.0, 0.0], [0.8, 0.1, 0.0, 0.0, 0.0],
                       [0.1, 0.0, 0.0, 0.0, 0.0], [0.0, 0.9, 0.9, 0.9, 0.9]],
                      dtype=np.float32)
    cm = per_label_confusion(y_true, y_prob, 0.5)["MI"]
    # MI truth: [1,0,0,1]; pred at 0.5: [0,0,0,1]
    tn, fp, fn, tp = cm.ravel()
    assert (tn, fp, fn, tp) == (2, 0, 1, 1)
