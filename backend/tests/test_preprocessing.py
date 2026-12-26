import numpy as np
import pytest

from helpers import make_feature_sequence
from ml.landmarks import FEATURE_DIM, PRESENCE_INDICES
from ml.preprocessing import (
    augment_sequence,
    pad_sequence,
    prepare_sequence,
    resample_sequence,
    validate_feature_sequence,
)


def _valid_sequence(frames=12):
    return np.asarray(make_feature_sequence("WATER", frames), dtype=np.float32)


def test_resample_sequence_changes_length_and_keeps_presence_binary():
    seq = _valid_sequence(10)
    out = resample_sequence(seq, 30)
    assert out.shape == (30, FEATURE_DIM)
    assert np.isfinite(out).all()
    assert set(np.unique(out[:, PRESENCE_INDICES])).issubset({0.0, 1.0})
    assert np.allclose(out[0], seq[0], atol=1e-5)
    assert np.allclose(out[-1], seq[-1], atol=1e-5)
    same = resample_sequence(seq, 10)
    assert np.allclose(same, seq)


def test_resample_sequence_handles_empty_and_single_frame():
    empty = resample_sequence(np.zeros((0, FEATURE_DIM)), 8)
    assert empty.shape == (8, FEATURE_DIM)
    assert not empty.any()
    single = resample_sequence(_valid_sequence(1), 8)
    assert single.shape == (8, FEATURE_DIM)
    assert np.allclose(single, single[0])


def test_pad_sequence_pads_with_zero_frames_and_truncates():
    seq = _valid_sequence(10)
    padded = pad_sequence(seq, 15)
    assert padded.shape == (15, FEATURE_DIM)
    assert np.allclose(padded[:10], seq)
    assert np.allclose(padded[10:], 0.0)
    truncated = pad_sequence(seq, 6)
    assert truncated.shape == (6, FEATURE_DIM)
    assert np.allclose(truncated, seq[:6])


def test_prepare_sequence_modes():
    seq = _valid_sequence(10)
    assert prepare_sequence(seq, 20, mode="resample").shape == (20, FEATURE_DIM)
    prepared = prepare_sequence(seq, 20, mode="pad")
    assert np.allclose(prepared[10:], 0.0)
    with pytest.raises(ValueError):
        prepare_sequence(seq, 20, mode="unknown")


def test_validation_accepts_valid_sequence_and_reports_problems():
    seq = _valid_sequence(12)
    assert validate_feature_sequence(seq, min_frames=8) == []

    assert validate_feature_sequence(np.zeros((12, FEATURE_DIM)), min_frames=8)
    assert any("no landmarks" in issue for issue in validate_feature_sequence(np.zeros((12, FEATURE_DIM))))
    assert any("too short" in issue for issue in validate_feature_sequence(seq[:3], min_frames=8))
    assert any("178" in issue for issue in validate_feature_sequence(np.zeros((12, 10)), min_frames=8))

    no_hands = seq.copy()
    for index in (0, 64):
        no_hands[:, index] = 0.0
    issues = validate_feature_sequence(no_hands, min_frames=8, require_hands=True)
    assert any("detected hand" in issue for issue in issues)

    with_nan = seq.copy()
    with_nan[2, 10] = np.nan
    assert any("NaN" in issue for issue in validate_feature_sequence(with_nan, min_frames=8))


def test_augmentation_only_changes_coordinates_of_present_blocks():
    # HELLO uses one right hand only, so absent left, pose and face blocks must stay zero.
    seq = np.asarray(make_feature_sequence("HELLO", 12), dtype=np.float32)
    original = seq.copy()
    augmented = augment_sequence(seq, np.random.default_rng(7), noise_std=0.02)
    assert augmented.shape == seq.shape
    assert np.allclose(seq, original), "Input must not be modified in place."
    assert np.array_equal(augmented[:, PRESENCE_INDICES], seq[:, PRESENCE_INDICES])
    assert not np.allclose(augmented, seq)
    assert np.allclose(augmented[:, :64], 0.0), "Absent left-hand block must remain zero."
    assert np.allclose(augmented[:, 128:], 0.0), "Absent pose and face blocks must remain zero."
    active = seq[:, 64] > 0.5
    assert active.any()
    assert not np.allclose(augmented[active, 65:128], seq[active, 65:128])


def test_sanitise_sequence_handles_non_finite_values():
    seq = _valid_sequence(10)
    seq[0, 5] = np.inf
    seq[1, 64] = np.nan
    out = resample_sequence(seq, 12)
    assert np.isfinite(out).all()
