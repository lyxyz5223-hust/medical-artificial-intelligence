"""Tests for the data layer: shapes, dtypes and the fast waveform reader.

The direct ``.dat`` parser is a performance optimisation; these tests prove it
is *equivalent* to the reference reader on real records, which is the only thing
that makes the optimisation acceptable.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data import (
    NUM_LEADS,
    SAMPLING_RATE,
    SIGNAL_LENGTH,
    AugmentConfig,
    augment,
    clip_outliers,
    load_metadata,
    read_record,
)

DATA_ROOT = "data/ptb_xl_1.0.3"


@pytest.fixture(scope="module")
def bundle():
    return load_metadata(DATA_ROOT, drop_unlabelled=True,
                         cache_csv="outputs/cache/metadata_test.csv")


def test_signal_constants():
    assert (NUM_LEADS, SIGNAL_LENGTH, SAMPLING_RATE) == (12, 1000, 100)


def test_read_record_shape_and_dtype(bundle):
    ecg_id = int(bundle.frame.index[0])
    sig = read_record(bundle.paths[ecg_id])
    assert sig.shape == (NUM_LEADS, SIGNAL_LENGTH)
    assert sig.dtype == np.float32
    assert np.isfinite(sig).all()


def test_fast_reader_matches_wfdb_reference(bundle):
    """The optimised .dat parser must be bit-identical to wfdb."""
    wfdb = pytest.importorskip("wfdb")

    for row in (0, 137, 500, 1200):
        ecg_id = int(bundle.frame.index[row])
        hea = bundle.paths[ecg_id]
        fast = read_record(hea)

        rec = wfdb.rdrecord(str(hea.with_suffix("")), physical=True)
        ref = np.asarray(rec.p_signal, dtype=np.float32).T

        assert fast.shape == ref.shape
        assert np.array_equal(fast, ref), f"mismatch on ecg_id {ecg_id}"


def test_read_record_units_are_millivolts(bundle):
    """PTB-XL ECG amplitudes are a few mV, not microvolts or raw ADU."""
    for row in range(0, 500, 50):
        sig = read_record(bundle.paths[int(bundle.frame.index[row])])
        assert 0.1 < float(np.abs(sig).max()) < 20.0


def test_clip_outliers_bounds():
    sig = np.array([[-30.0, 0.0, 30.0]], dtype=np.float32)
    out = clip_outliers(sig)
    assert out.min() == -10.0
    assert out.max() == 10.0


def test_augment_preserves_shape_and_dtype():
    rng = np.random.default_rng(0)
    sig = rng.normal(size=(NUM_LEADS, SIGNAL_LENGTH)).astype(np.float32)
    cfg = AugmentConfig()
    out = augment(sig, rng, cfg)
    assert out.shape == sig.shape
    assert out.dtype == np.float32
    assert not np.array_equal(out, sig)


def test_augment_disabled_is_identity():
    rng = np.random.default_rng(0)
    sig = rng.normal(size=(NUM_LEADS, SIGNAL_LENGTH)).astype(np.float32)
    out = augment(sig, rng, AugmentConfig(enabled=False))
    assert np.array_equal(out, sig)


def test_augment_time_shift_is_circular():
    rng = np.random.default_rng(3)
    sig = np.tile(np.linspace(0, 1, SIGNAL_LENGTH, dtype=np.float32), (NUM_LEADS, 1))
    cfg = AugmentConfig(noise_std=(0.0, 0.0), scale_range=(1.0, 1.0),
                        lead_dropout_p=0.0, time_shift=10)
    out = augment(sig, rng, cfg)
    # Circular shift keeps every value present, just relocated.
    assert out.shape == sig.shape
    assert np.allclose(np.sort(out[0]), np.sort(sig[0]))


def test_augment_lead_dropout_can_zero_a_lead():
    rng = np.random.default_rng(0)
    sig = np.ones((NUM_LEADS, SIGNAL_LENGTH), dtype=np.float32)
    cfg = AugmentConfig(noise_std=(0.0, 0.0), scale_range=(1.0, 1.0),
                        lead_dropout_p=1.0, time_shift=0)
    out = augment(sig, rng, cfg)
    assert np.allclose(out, 0.0)


def test_bundle_labels_match_frame_columns(bundle):
    from src.labels import LABEL_ORDER, label_matrix_from_frame

    rebuilt = label_matrix_from_frame(bundle.frame)
    assert rebuilt.shape == bundle.labels.shape
    assert np.array_equal(rebuilt, bundle.labels)
    assert bundle.labels.shape[1] == len(LABEL_ORDER)


def test_bundle_has_no_all_zero_labels_when_filtered(bundle):
    assert bundle.labels.sum(axis=1).min() > 0


def test_metadata_columns_present(bundle):
    for col in ("patient_id", "strat_fold", "filename_lr", "scp_codes", "report"):
        assert col in bundle.frame.columns
