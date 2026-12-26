"""Sequence preprocessing helpers: validation, resampling, padding, augmentation."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from .landmarks import (
    BLOCK_COORD_INDICES,
    FEATURE_DIM,
    PRESENCE_INDICES,
    SEQ_LEN,
    TARGET_FPS,
    hands_present,
)

MIN_RAW_FRAMES = 8
MAX_RAW_FRAMES = 300
DEFAULT_AUGMENTATION_NOISE = 0.012


def sanitise_sequence(sequence: Iterable[Iterable[float]]) -> np.ndarray:
    """Return a finite float32 (T, FEATURE_DIM) array."""
    arr = np.asarray(sequence, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != FEATURE_DIM:
        raise ValueError(f"Expected a sequence with {FEATURE_DIM} features per frame.")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr.astype(np.float32)


def validate_feature_sequence(
    sequence: Iterable[Iterable[float]],
    *,
    min_frames: int = 1,
    require_hands: bool = True,
) -> list[str]:
    """Return a list of usability problems. An empty list means valid."""
    issues: list[str] = []
    try:
        arr = np.asarray(sequence, dtype=np.float32)
    except (TypeError, ValueError):
        return ["Sequence is not numeric."]
    if arr.ndim != 2:
        return ["Sequence must be a 2-D array (frames x features)."]
    if arr.shape[1] != FEATURE_DIM:
        return [f"Expected {FEATURE_DIM} features per frame, got {arr.shape[1]}."]
    if arr.shape[0] < min_frames:
        issues.append(f"Sequence is too short: {arr.shape[0]} frames (minimum {min_frames}).")
    if not np.isfinite(arr).all():
        issues.append("Sequence contains NaN or infinite values.")
    if arr.shape[0] == 0:
        return issues
    informative = int(np.count_nonzero(np.any(np.abs(arr) > 1e-7, axis=1)))
    if informative == 0:
        issues.append("Sequence contains no landmarks.")
    if require_hands:
        hand_frames = int(np.count_nonzero(hands_present(arr)))
        minimum_hand_frames = max(2, int(math.ceil(arr.shape[0] * 0.15)))
        if hand_frames < minimum_hand_frames:
            issues.append(
                "Not enough frames with a detected hand "
                f"({hand_frames}/{arr.shape[0]} frames; need at least {minimum_hand_frames})."
            )
    return issues


def resample_sequence(sequence: Iterable[Iterable[float]], target_len: int = SEQ_LEN) -> np.ndarray:
    """Resample a sequence to target_len frames with linear interpolation."""
    if target_len < 1:
        raise ValueError("target_len must be at least 1.")
    arr = sanitise_sequence(sequence)
    source_len = arr.shape[0]
    if source_len == 0:
        return np.zeros((target_len, FEATURE_DIM), dtype=np.float32)
    if source_len == target_len:
        return arr.copy()
    if source_len == 1:
        return np.repeat(arr, target_len, axis=0).astype(np.float32)

    source_positions = np.linspace(0.0, 1.0, source_len)
    target_positions = np.linspace(0.0, 1.0, target_len)
    result = np.empty((target_len, FEATURE_DIM), dtype=np.float32)
    for column in range(FEATURE_DIM):
        result[:, column] = np.interp(target_positions, source_positions, arr[:, column])
    # Presence flags stay binary after interpolation.
    for index in PRESENCE_INDICES:
        result[:, index] = (result[:, index] >= 0.5).astype(np.float32)
    return np.clip(result, -5.0, 5.0).astype(np.float32)


def pad_sequence(sequence: Iterable[Iterable[float]], target_len: int = SEQ_LEN) -> np.ndarray:
    """Truncate or right-pad with zero frames. Zero frames are masked by the model."""
    arr = sanitise_sequence(sequence)
    if arr.shape[0] >= target_len:
        return arr[:target_len].copy()
    padded = np.zeros((target_len, FEATURE_DIM), dtype=np.float32)
    padded[: arr.shape[0]] = arr
    return padded


def prepare_sequence(
    sequence: Iterable[Iterable[float]],
    seq_len: int = SEQ_LEN,
    *,
    mode: str = "resample",
) -> np.ndarray:
    """Prepare a sequence for the model using resampling or padding."""
    if mode == "resample":
        return resample_sequence(sequence, seq_len)
    if mode == "pad":
        return pad_sequence(sequence, seq_len)
    raise ValueError("mode must be 'resample' or 'pad'.")


def augment_sequence(
    sequence: Iterable[Iterable[float]],
    rng: np.random.Generator | None = None,
    noise_std: float = DEFAULT_AUGMENTATION_NOISE,
) -> np.ndarray:
    """Add small Gaussian jitter to coordinates of detected blocks.

    Presence flags and missing blocks are unchanged. No mirroring or hand
    swapping is used because those operations can change the meaning of a sign.
    """
    arr = sanitise_sequence(sequence).copy()
    generator = rng if rng is not None else np.random.default_rng()
    noise = generator.normal(0.0, noise_std, size=arr.shape).astype(np.float32)
    for presence_index, coord_indices in BLOCK_COORD_INDICES:
        active = arr[:, presence_index] > 0.5
        if np.any(active):
            block = arr[np.ix_(active, coord_indices)]
            arr[np.ix_(active, coord_indices)] = np.clip(block + noise[np.ix_(active, coord_indices)], -5.0, 5.0)
    return arr


def make_copy_augmentation(sequence: Iterable[Iterable[float]], copies: int = 1, seed: int = 42) -> list[np.ndarray]:
    """Create `copies` augmented variants for training only."""
    rng = np.random.default_rng(seed)
    return [augment_sequence(sequence, rng) for _ in range(max(0, copies))]


__all__ = [
    "DEFAULT_AUGMENTATION_NOISE",
    "FEATURE_DIM",
    "MAX_RAW_FRAMES",
    "MIN_RAW_FRAMES",
    "SEQ_LEN",
    "TARGET_FPS",
    "augment_sequence",
    "make_copy_augmentation",
    "pad_sequence",
    "prepare_sequence",
    "resample_sequence",
    "sanitise_sequence",
    "validate_feature_sequence",
]
