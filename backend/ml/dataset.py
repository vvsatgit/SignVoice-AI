"""Dataset storage, loading, validation and leakage-safe splitting."""

from __future__ import annotations

import json
from functools import lru_cache
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from .landmarks import FEATURE_DIM, FEATURE_VERSION, SEQ_LEN, TARGET_FPS
from .preprocessing import (
    MAX_RAW_FRAMES,
    MIN_RAW_FRAMES,
    augment_sequence,
    prepare_sequence,
    resample_sequence,
    sanitise_sequence,
    validate_feature_sequence,
)

LABEL_PATTERN = re.compile(r"^(?:[A-Z][A-Z0-9 ]{0,29}|[0-9]{1,6})$")
ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
MIN_SAMPLES_PER_CLASS = 3


def canonical_label(raw: str) -> str:
    """Return an uppercase, space-separated label such as 'THANK YOU'."""
    if raw is None:
        raise ValueError("Sign label is required.")
    value = str(raw).strip().upper()
    value = re.sub(r"[_\-]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    if not LABEL_PATTERN.match(value):
        raise ValueError(
            "Label must start with a letter, use only letters, digits and spaces, "
            "and be at most 30 characters long."
        )
    return value


def label_to_slug(label: str) -> str:
    """Filesystem-safe directory name for a canonical label."""
    return canonical_label(label).replace(" ", "_")


def clean_id(value: str | None, default: str, field_name: str) -> str:
    text = (value or "").strip()
    if not text:
        return default
    if not ID_PATTERN.match(text):
        raise ValueError(f"{field_name} must use 1-64 letters, digits, dot, dash or underscore.")
    return text


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class LoadedSample:
    sample_id: str
    label: str
    signer_id: str
    session_id: str
    timestamp: str
    duration_ms: float
    feature_version: str
    features: np.ndarray
    path: Path
    source: str = "local"


@dataclass
class DatasetBundle:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    labels: list[str]
    label_to_index: dict[str, int]
    split: dict[str, Any]
    class_counts: dict[str, int]
    augmentation: dict[str, Any]
    signers: list[str]
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------- writing
def save_sample(
    dataset_dir: str | Path,
    *,
    label: str,
    features: Any,
    signer_id: str | None = None,
    session_id: str | None = None,
    timestamp: str | None = None,
    duration_ms: float | None = None,
    frames_per_second: float = TARGET_FPS,
    source: str = "browser",
) -> dict[str, Any]:
    """Validate and save one landmark sequence as an .npz sample file."""
    dataset_dir = Path(dataset_dir)
    canonical = canonical_label(label)
    signer = clean_id(signer_id, "anonymous", "signer_id")
    session = clean_id(session_id, f"session-{uuid.uuid4().hex[:8]}", "session_id")
    arr = sanitise_sequence(features)
    if arr.shape[0] < MIN_RAW_FRAMES:
        raise ValueError(f"Sequence is too short: {arr.shape[0]} frames (minimum {MIN_RAW_FRAMES}).")
    if arr.shape[0] > MAX_RAW_FRAMES:
        raise ValueError(f"Sequence is too long: {arr.shape[0]} frames (maximum {MAX_RAW_FRAMES}).")
    issues = validate_feature_sequence(arr, min_frames=MIN_RAW_FRAMES, require_hands=True)
    if issues:
        raise ValueError(" ".join(issues))

    sample_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:10]}"
    fps = float(frames_per_second) if frames_per_second and frames_per_second > 0 else float(TARGET_FPS)
    computed_duration = round(arr.shape[0] / fps * 1000.0, 1)
    record = {
        "sample_id": sample_id,
        "label": canonical,
        "signer_id": signer,
        "session_id": session,
        "timestamp": timestamp or utc_now_iso(),
        "duration_ms": round(float(duration_ms), 1) if duration_ms is not None else computed_duration,
        "frame_count": int(arr.shape[0]),
        "frames_per_second": fps,
        "feature_version": FEATURE_VERSION,
        "feature_dim": FEATURE_DIM,
        "source": source,
    }
    folder = dataset_dir / "samples" / label_to_slug(canonical)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{sample_id}.npz"
    temp = folder / f".{sample_id}.tmp.npz"
    with open(temp, "wb") as handle:
        np.savez_compressed(
            handle,
            features=arr.astype(np.float32),
            metadata=np.array(json.dumps(record, ensure_ascii=False)),
        )
    os.replace(temp, target)
    return record


# --------------------------------------------------------------------- reading
def _read_metadata(npz_path: Path):
    try:
        return _cached_metadata(npz_path, npz_path.stat().st_mtime_ns)
    except OSError:
        return None


@lru_cache(maxsize=5000)
def _cached_metadata(npz_path: Path, modified_ns: int) -> tuple[dict[str, Any], np.ndarray] | None:
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            if "features" not in data or "metadata" not in data:
                return None
            features = np.asarray(data["features"], dtype=np.float32)
            metadata_raw = data["metadata"]
            metadata = json.loads(str(metadata_raw.item() if metadata_raw.ndim == 0 else metadata_raw))
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(metadata, dict):
        return None
    if features.ndim != 2 or features.shape[1] != FEATURE_DIM:
        return None
    return metadata, features


def list_samples(dataset_dir: str | Path, label: str | None = None) -> list[dict[str, Any]]:
    """List metadata for saved samples, optionally filtered by label."""
    dataset_dir = Path(dataset_dir)
    wanted = canonical_label(label) if label else None
    samples_dir = dataset_dir / "samples"
    if not samples_dir.exists():
        return []
    rows: list[dict[str, Any]] = []
    for path in samples_dir.glob((label_to_slug(wanted) if wanted else "*") + "/*.npz"):
        result = _read_metadata(path)
        if result is None:
            continue
        metadata, features = result
        if wanted is not None and metadata.get("label") != wanted:
            continue
        metadata = dict(metadata)
        metadata["frames"] = int(features.shape[0])
        metadata["size_bytes"] = path.stat().st_size
        rows.append(metadata)
    rows.sort(key=lambda row: str(row.get("timestamp", "")), reverse=True)
    return rows


def load_samples_with_issues(dataset_dir: str | Path) -> tuple[list[LoadedSample], list[str]]:
    """Load every valid sample. Corrupt or incompatible files are reported, not used."""
    dataset_dir = Path(dataset_dir)
    samples_dir = dataset_dir / "samples"
    samples: list[LoadedSample] = []
    issues: list[str] = []
    if not samples_dir.exists():
        return samples, issues
    for path in sorted(samples_dir.glob("*/*.npz")):
        result = _read_metadata(path)
        if result is None:
            issues.append(f"Skipped unreadable sample: {path.name}")
            continue
        metadata, features = result
        if metadata.get("feature_version") != FEATURE_VERSION:
            issues.append(
                f"Skipped {path.name}: feature version {metadata.get('feature_version')!r} "
                f"does not match {FEATURE_VERSION!r}."
            )
            continue
        try:
            label = canonical_label(str(metadata.get("label", "")))
        except ValueError:
            issues.append(f"Skipped {path.name}: invalid label.")
            continue
        sample_issues = validate_feature_sequence(features, min_frames=MIN_RAW_FRAMES, require_hands=True)
        if sample_issues:
            issues.append(f"Skipped {path.name}: {' '.join(sample_issues)}")
            continue
        samples.append(
            LoadedSample(
                sample_id=str(metadata.get("sample_id") or path.stem),
                label=label,
                signer_id=str(metadata.get("signer_id") or "anonymous"),
                session_id=str(metadata.get("session_id") or path.stem),
                timestamp=str(metadata.get("timestamp") or ""),
                duration_ms=float(metadata.get("duration_ms") or 0.0),
                feature_version=str(metadata.get("feature_version")),
                features=features,
                path=path,
                source=metadata.get("source","local"),
            )
        )
    return samples, issues


def load_samples(dataset_dir: str | Path) -> list[LoadedSample]:
    samples, _ = load_samples_with_issues(dataset_dir)
    return samples


def delete_sample(dataset_dir: str | Path, sample_id: str) -> bool:
    """Delete a sample by its ID. Returns False when no matching file exists."""
    if not re.match(r"^[A-Za-z0-9_.-]{1,80}$", sample_id or ""):
        raise ValueError("Invalid sample ID.")
    dataset_dir = Path(dataset_dir)
    matches = list((dataset_dir / "samples").glob(f"*/{sample_id}.npz"))
    if not matches:
        return False
    for path in matches:
        path.unlink(missing_ok=True)
    return True


def dataset_stats(dataset_dir: str | Path, collection: str = "all") -> dict[str, Any]:
    """Summarise sample counts, signers and dataset health."""
    folder = Path(dataset_dir) / "samples"
    stamps = tuple(sorted((p.name,p.stat().st_mtime_ns) for p in folder.iterdir() if p.is_dir())) if folder.exists() else ()
    return _stats(Path(dataset_dir),collection,stamps)

@lru_cache(maxsize=8)
def _stats(dataset_dir,collection,stamps):
    samples, issues = load_samples_with_issues(dataset_dir)
    per_label: dict[str, int] = {}
    sources = {}
    signers: set[str] = set()
    sessions: set[str] = set()
    for sample in samples:
        origin = "include" if sample.source == "INCLUDE" else "local"
        if collection not in ("all",origin): continue
        sources.setdefault(sample.label,set()).add(origin)
        per_label[sample.label] = per_label.get(sample.label, 0) + 1
        if sample.signer_id != "unknown":
            signers.add(sample.signer_id)
        sessions.add(sample.session_id)
    return {
        "total_samples": sum(per_label.values()),
        "sources": {k:sorted(v) for k,v in sources.items()},
        "per_label": dict(sorted(per_label.items())),
        "labels": sorted(per_label.keys()),
        "num_labels": len(per_label),
        "signers": sorted(signers),
        "num_signers": len(signers),
        "num_sessions": len(sessions),
        "feature_version": FEATURE_VERSION,
        "feature_dim": FEATURE_DIM,
        "sequence_length": SEQ_LEN,
        "target_fps": TARGET_FPS,
        "issues": issues,
        "min_samples_per_class": MIN_SAMPLES_PER_CLASS,
    }


# ----------------------------------------------------------------------- splits
def _valid_splits(
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    y: np.ndarray,
    num_classes: int,
) -> bool:
    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        return False
    if len(set(train_idx) | set(val_idx) | set(test_idx)) != len(train_idx) + len(val_idx) + len(test_idx):
        return False
    train_classes = set(int(v) for v in y[train_idx])
    return len(train_classes) == num_classes


def split_indices(
    samples: list[LoadedSample],
    y: np.ndarray,
    num_classes: int,
    *,
    test_size: float = 0.15,
    val_size: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, list[str]]:
    """Create train/validation/test indices, grouped by signer/session when possible.

    Every sample appears in exactly one split. Group splitting is used when at
    least three distinct signers (or sessions) exist and the grouped split keeps
    every class in the training set. Otherwise a deterministic stratified split
    is used and a warning is recorded.
    """
    n = len(samples)
    if n < num_classes * MIN_SAMPLES_PER_CLASS:
        raise ValueError(
            f"Need at least {MIN_SAMPLES_PER_CLASS} samples per sign "
            f"({num_classes} signs x {MIN_SAMPLES_PER_CLASS} = {num_classes * MIN_SAMPLES_PER_CLASS} samples)."
        )
    indices = np.arange(n)
    warnings: list[str] = []

    # Prefer signer-disjoint groups, then session-disjoint groups.
    group_candidates: list[tuple[str, np.ndarray]] = []
    signer_groups = np.array([s.signer_id for s in samples], dtype=object)
    session_groups = np.array([s.session_id for s in samples], dtype=object)
    if len(set(signer_groups.tolist())) >= 3:
        group_candidates.append(("signer_id", signer_groups))
    if len(set(session_groups.tolist())) >= 3:
        group_candidates.append(("session_id", session_groups))

    for key_name, groups in group_candidates:
        try:
            first = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
            train_part, test_idx = next(first.split(indices, y, groups))
            val_relative = val_size / max(1.0 - test_size, 1e-6)
            val_relative = min(max(val_relative, 0.05), 0.5)
            second = GroupShuffleSplit(n_splits=1, test_size=val_relative, random_state=seed + 1)
            train_rel, val_rel = next(second.split(train_part, y[train_part], groups[train_part]))
            train_idx = np.sort(train_part[train_rel])
            val_idx = np.sort(train_part[val_rel])
            test_idx = np.sort(test_idx)
            if _valid_splits(train_idx, val_idx, test_idx, y, num_classes):
                # Confirm that no group crosses a split boundary.
                def groups_of(part: np.ndarray) -> set:
                    return set(groups[part].tolist())

                if not (
                    groups_of(train_idx) & groups_of(val_idx)
                    or groups_of(train_idx) & groups_of(test_idx)
                    or groups_of(val_idx) & groups_of(test_idx)
                ):
                    return train_idx, val_idx, test_idx, f"group_{key_name}", warnings
        except ValueError:
            pass
        warnings.append(f"Grouped split by {key_name} could not keep every class in training; trying another method.")

    # Deterministic stratified fallback: per-class allocation.
    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    for class_index in range(num_classes):
        class_indices = indices[y == class_index].copy()
        rng.shuffle(class_indices)
        count = len(class_indices)
        n_test = max(1, int(round(count * test_size)))
        n_test = min(n_test, count - 2)
        remainder = class_indices[n_test:]
        n_val = max(1, int(round(count * val_size)))
        n_val = min(n_val, len(remainder) - 1)
        test_parts.append(class_indices[:n_test])
        val_parts.append(remainder[:n_val])
        train_parts.append(remainder[n_val:])
    train_idx = np.sort(np.concatenate(train_parts))
    val_idx = np.sort(np.concatenate(val_parts))
    test_idx = np.sort(np.concatenate(test_parts))
    if not _valid_splits(train_idx, val_idx, test_idx, y, num_classes):
        raise ValueError("Could not create valid train/validation/test splits from this dataset.")
    warnings.append(
        "No signer/session-disjoint split was possible. Samples were split randomly by class. "
        "Add samples from at least three signers or sessions for a leakage-safe grouped split."
    )
    return train_idx, val_idx, test_idx, "stratified_random", warnings


def build_dataset(
    samples: list[LoadedSample],
    *,
    seq_len: int = SEQ_LEN,
    test_size: float = 0.15,
    val_size: float = 0.15,
    seed: int = 42,
    augment: bool = True,
    augment_copies: int = 1,
) -> DatasetBundle:
    """Build model-ready arrays (N, seq_len, FEATURE_DIM) from loaded samples."""
    if not samples:
        raise ValueError("Dataset is empty. Collect landmark samples before training.")
    labels = sorted({sample.label for sample in samples})
    if len(labels) < 2:
        raise ValueError("At least two different signs are needed to train a classifier.")
    label_to_index = {label: index for index, label in enumerate(labels)}
    y = np.array([label_to_index[sample.label] for sample in samples], dtype=np.int64)
    class_counts = {label: int(np.sum(y == index)) for index, label in enumerate(labels)}

    train_idx, val_idx, test_idx, split_method, warnings = split_indices(
        samples,
        y,
        len(labels),
        test_size=test_size,
        val_size=val_size,
        seed=seed,
    )

    sequences = [resample_sequence(sample.features, seq_len) for sample in samples]
    X = np.stack(sequences).astype(np.float32)

    X_train = X[train_idx].copy()
    y_train = y[train_idx].copy()
    X_val = X[val_idx].copy()
    y_val = y[val_idx].copy()
    X_test = X[test_idx].copy()
    y_test = y[test_idx].copy()

    original_train_count = int(len(y_train))
    augmented_count = 0
    if augment and augment_copies > 0:
        rng = np.random.default_rng(seed + 17)
        extra_x: list[np.ndarray] = []
        extra_y: list[int] = []
        for row, target in zip(X_train, y_train):
            for _ in range(augment_copies):
                extra_x.append(augment_sequence(row, rng))
                extra_y.append(int(target))
        if extra_x:
            X_train = np.concatenate([X_train, np.stack(extra_x).astype(np.float32)], axis=0)
            y_train = np.concatenate([y_train, np.array(extra_y, dtype=np.int64)], axis=0)
            augmented_count = len(extra_x)

    split = {
        "method": split_method,
        "seed": seed,
        "test_size": test_size,
        "val_size": val_size,
        "train_ids": [samples[i].sample_id for i in train_idx],
        "val_ids": [samples[i].sample_id for i in val_idx],
        "test_ids": [samples[i].sample_id for i in test_idx],
        "train_groups": sorted({samples[i].signer_id for i in train_idx}),
        "val_groups": sorted({samples[i].signer_id for i in val_idx}),
        "test_groups": sorted({samples[i].signer_id for i in test_idx}),
        "train_original_count": original_train_count,
        "train_augmented_count": augmented_count,
        "warnings": warnings,
    }
    return DatasetBundle(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        labels=labels,
        label_to_index=label_to_index,
        split=split,
        class_counts=class_counts,
        augmentation={
            "enabled": bool(augment),
            "copies_per_training_sample": int(augment_copies) if augment else 0,
            "method": "gaussian_coordinate_jitter",
            "noise_std": 0.012,
            "applied_to": "training split only",
            "augmented_samples": augmented_count,
        },
        signers=sorted({sample.signer_id for sample in samples}),
        warnings=warnings,
    )


def sequences_for_sample_ids(
    samples: list[LoadedSample],
    sample_ids: list[str],
    *,
    label_to_index: dict[str, int],
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build X and y for specific sample IDs (used by evaluation)."""
    wanted = set(sample_ids)
    chosen = [sample for sample in samples if sample.sample_id in wanted]
    missing = sorted(wanted - {sample.sample_id for sample in chosen})
    if not chosen:
        raise ValueError("None of the requested evaluation samples were found in the dataset.")
    unknown_labels = sorted({sample.label for sample in chosen if sample.label not in label_to_index})
    if unknown_labels:
        raise ValueError("Evaluation samples contain labels unknown to the model: " + ", ".join(unknown_labels))
    X = np.stack([prepare_sequence(sample.features, seq_len, mode="resample") for sample in chosen]).astype(np.float32)
    y = np.array([label_to_index[sample.label] for sample in chosen], dtype=np.int64)
    return X, y, missing


def label_distribution(samples: list[LoadedSample]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample.label] = counts.get(sample.label, 0) + 1
    return dict(sorted(counts.items()))


__all__ = [
    "DatasetBundle",
    "LoadedSample",
    "MIN_SAMPLES_PER_CLASS",
    "build_dataset",
    "canonical_label",
    "clean_id",
    "dataset_stats",
    "delete_sample",
    "label_distribution",
    "label_to_slug",
    "list_samples",
    "load_samples",
    "load_samples_with_issues",
    "save_sample",
    "sequences_for_sample_ids",
    "split_indices",
    "utc_now_iso",
]
