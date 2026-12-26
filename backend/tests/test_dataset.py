import json
from pathlib import Path

import numpy as np
import pytest

from helpers import build_synthetic_dataset, save_synthetic_sample
from ml.dataset import (
    build_dataset,
    canonical_label,
    dataset_stats,
    delete_sample,
    label_to_slug,
    list_samples,
    load_samples,
    load_samples_with_issues,
    sequences_for_sample_ids,
    split_indices,
)
from ml.landmarks import FEATURE_DIM, FEATURE_VERSION


def test_canonical_label_normalisation_and_validation():
    assert canonical_label("hello") == "HELLO"
    assert canonical_label("  thank_you ") == "THANK YOU"
    assert canonical_label("good-morning") == "GOOD MORNING"
    assert label_to_slug("Thank you") == "THANK_YOU"
    for bad in ("", "1HELLO", "HELLO!", "A" * 31, None):
        with pytest.raises(ValueError):
            canonical_label(bad)  # type: ignore[arg-type]


def test_save_list_load_delete_sample_roundtrip(tmp_path: Path):
    dataset_dir = tmp_path / "datasets"
    record = save_synthetic_sample(dataset_dir, label="Hello", signer_id="signer-1", index=1)
    assert record["label"] == "HELLO"
    assert record["feature_version"] == FEATURE_VERSION
    assert record["signer_id"] == "signer-1"
    assert record["frame_count"] == 30
    assert record["duration_ms"] == pytest.approx(2500.0, abs=1.0)
    saved_file = dataset_dir / "samples" / "HELLO" / f"{record['sample_id']}.npz"
    assert saved_file.is_file()

    with np.load(saved_file, allow_pickle=False) as data:
        assert data["features"].shape == (30, FEATURE_DIM)
        meta = json.loads(str(data["metadata"].item()))
        assert meta["label"] == "HELLO"
        assert meta["source"] == "pytest-synthetic"

    listed = list_samples(dataset_dir)
    assert len(listed) == 1
    assert listed[0]["sample_id"] == record["sample_id"]
    assert list_samples(dataset_dir, "Hello")[0]["label"] == "HELLO"
    assert list_samples(dataset_dir, "WATER") == []

    loaded = load_samples(dataset_dir)
    assert len(loaded) == 1
    assert loaded[0].features.shape == (30, FEATURE_DIM)
    stats = dataset_stats(dataset_dir)
    assert stats["total_samples"] == 1
    assert stats["per_label"] == {"HELLO": 1}
    assert stats["num_signers"] == 1

    assert delete_sample(dataset_dir, record["sample_id"]) is True
    assert delete_sample(dataset_dir, record["sample_id"]) is False
    assert dataset_stats(dataset_dir)["total_samples"] == 0
    with pytest.raises(ValueError):
        delete_sample(dataset_dir, "../escape")


def test_save_sample_rejects_unusable_sequences(tmp_path: Path):
    dataset_dir = tmp_path / "datasets"
    empty_features = np.zeros((30, FEATURE_DIM), dtype=np.float32)
    with pytest.raises(ValueError, match="Not enough frames"):
        save_synthetic_sample(dataset_dir, label="HELLO", signer_id="s1", variant="NONE")
    with pytest.raises(ValueError, match="too short"):
        save_synthetic_sample(dataset_dir, label="HELLO", signer_id="s1", frames=4)
    with pytest.raises(ValueError):
        from ml.dataset import save_sample

        save_sample(dataset_dir, label="HELLO", features=empty_features, signer_id="s1")
    with pytest.raises(ValueError):
        save_synthetic_sample(dataset_dir, label="BAD LABEL!", signer_id="s1")
    with pytest.raises(ValueError):
        save_synthetic_sample(dataset_dir, label="HELLO", signer_id="bad signer!")


def test_corrupt_and_incompatible_files_are_reported_not_loaded(tmp_path: Path):
    dataset_dir = tmp_path / "datasets"
    record = save_synthetic_sample(dataset_dir, label="HELLO", signer_id="s1")
    folder = dataset_dir / "samples" / "HELLO"
    (folder / "broken.npz").write_bytes(b"not a real npz file")
    np.savez_compressed(
        folder / "old_version.npz",
        features=np.zeros((30, FEATURE_DIM), dtype=np.float32),
        metadata=np.array(json.dumps({"sample_id": "old", "label": "HELLO", "feature_version": "v0"})),
    )
    samples, issues = load_samples_with_issues(dataset_dir)
    assert [sample.sample_id for sample in samples] == [record["sample_id"]]
    assert len(issues) == 2
    assert any("unreadable" in issue for issue in issues)
    assert any("feature version" in issue for issue in issues)


def test_grouped_split_is_leakage_safe_and_keeps_all_classes(tmp_path: Path):
    dataset_dir = tmp_path / "datasets"
    total = build_synthetic_dataset(dataset_dir)
    assert total == 16
    samples = load_samples(dataset_dir)
    y = np.array([0 if sample.label == "HELLO" else 1 for sample in samples])
    train_idx, val_idx, test_idx, method, warnings = split_indices(samples, y, 2, seed=42)
    assert method == "group_signer_id"
    assert warnings == []
    all_indices = list(train_idx) + list(val_idx) + list(test_idx)
    assert sorted(all_indices) == list(range(len(samples)))
    assert len(set(all_indices)) == len(all_indices), "No sample may appear in more than one split."
    train_groups = {samples[i].signer_id for i in train_idx}
    val_groups = {samples[i].signer_id for i in val_idx}
    test_groups = {samples[i].signer_id for i in test_idx}
    assert not (train_groups & val_groups)
    assert not (train_groups & test_groups)
    assert not (val_groups & test_groups)
    assert set(y[train_idx].tolist()) == {0, 1}
    assert len(val_idx) > 0 and len(test_idx) > 0


def test_random_fallback_when_only_one_signer(tmp_path: Path):
    dataset_dir = tmp_path / "datasets"
    for label in ("HELLO", "WATER"):
        for index in range(5):
            save_synthetic_sample(dataset_dir, label=label, signer_id="one-signer", index=index)
    samples = load_samples(dataset_dir)
    y = np.array([0 if sample.label == "HELLO" else 1 for sample in samples])
    train_idx, val_idx, test_idx, method, warnings = split_indices(samples, y, 2, seed=11)
    assert method == "stratified_random"
    assert warnings and "grouped split" in warnings[0]
    all_indices = list(train_idx) + list(val_idx) + list(test_idx)
    assert sorted(all_indices) == list(range(len(samples)))
    assert set(y[train_idx].tolist()) == {0, 1}
    assert set(y[val_idx].tolist()) == {0, 1}
    assert set(y[test_idx].tolist()) == {0, 1}


def test_build_dataset_creates_model_ready_arrays_and_only_augments_train(tmp_path: Path):
    dataset_dir = tmp_path / "datasets"
    build_synthetic_dataset(dataset_dir)
    samples = load_samples(dataset_dir)
    bundle = build_dataset(samples, seq_len=20, seed=3, augment=True, augment_copies=1)
    assert bundle.labels == ["HELLO", "WATER"]
    assert bundle.X_train.shape[1:] == (20, FEATURE_DIM)
    assert bundle.X_val.shape[1:] == (20, FEATURE_DIM)
    assert bundle.X_test.shape[1:] == (20, FEATURE_DIM)
    assert len(bundle.split["train_ids"]) + len(bundle.split["val_ids"]) + len(bundle.split["test_ids"]) == len(samples)
    assert not set(bundle.split["train_ids"]) & set(bundle.split["test_ids"])
    assert not set(bundle.split["train_ids"]) & set(bundle.split["val_ids"])
    assert not set(bundle.split["val_ids"]) & set(bundle.split["test_ids"])
    assert bundle.split["train_augmented_count"] == len(bundle.split["train_ids"])
    assert len(bundle.y_train) == len(bundle.split["train_ids"]) + bundle.split["train_augmented_count"]
    assert len(bundle.y_val) == len(bundle.split["val_ids"])
    assert len(bundle.y_test) == len(bundle.split["test_ids"])
    assert bundle.class_counts == {"HELLO": 8, "WATER": 8}

    no_aug = build_dataset(samples, seq_len=20, seed=3, augment=False)
    assert no_aug.split["train_augmented_count"] == 0
    assert len(no_aug.y_train) == len(no_aug.split["train_ids"])


def test_build_dataset_needs_two_classes_and_three_samples_each(tmp_path: Path):
    dataset_dir = tmp_path / "datasets"
    save_synthetic_sample(dataset_dir, label="HELLO", signer_id="s1")
    samples = load_samples(dataset_dir)
    with pytest.raises(ValueError, match="At least two"):
        build_dataset(samples)
    for index in range(2):
        save_synthetic_sample(dataset_dir, label="WATER", signer_id="s1", index=index)
    samples = load_samples(dataset_dir)
    with pytest.raises(ValueError, match="at least 3 samples per sign"):
        build_dataset(samples)
    with pytest.raises(ValueError, match="empty"):
        build_dataset([])


def test_sequences_for_sample_ids(tmp_path: Path):
    dataset_dir = tmp_path / "datasets"
    build_synthetic_dataset(dataset_dir)
    samples = load_samples(dataset_dir)
    hello_id = next(sample.sample_id for sample in samples if sample.label == "HELLO")
    water_id = next(sample.sample_id for sample in samples if sample.label == "WATER")
    ids = [hello_id, water_id]
    X, y, missing = sequences_for_sample_ids(
        samples, ids, label_to_index={"HELLO": 0, "WATER": 1}, seq_len=16
    )
    assert X.shape == (2, 16, FEATURE_DIM)
    assert y.shape == (2,)
    assert set(y.tolist()) == {0, 1}
    assert missing == []
    with pytest.raises(ValueError, match="unknown"):
        sequences_for_sample_ids(samples, ids, label_to_index={"HELLO": 0}, seq_len=16)
