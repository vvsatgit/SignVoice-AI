"""Build model-ready dataset arrays and split reports from collected samples.

Example (run from backend/):
    python -m ml.preprocess_data --dataset-dir data/datasets --output-dir data/processed
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .dataset import build_dataset, load_samples_with_issues
from .inference import atomic_json
from .landmarks import FEATURE_DIM, FEATURE_VERSION, SEQ_LEN


def prepare_dataset(
    *,
    dataset_dir: str | Path,
    output_dir: str | Path,
    seq_len: int = SEQ_LEN,
    test_size: float = 0.15,
    val_size: float = 0.15,
    seed: int = 42,
    augment: bool = True,
    augment_copies: int = 1,
) -> dict[str, Any]:
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    samples, issues = load_samples_with_issues(dataset_dir)
    if not samples:
        raise ValueError("Dataset is empty. Collect landmark samples before preprocessing.")
    bundle = build_dataset(
        samples,
        seq_len=seq_len,
        test_size=test_size,
        val_size=val_size,
        seed=seed,
        augment=augment,
        augment_copies=augment_copies,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "dataset.npz",
        X_train=bundle.X_train,
        y_train=bundle.y_train,
        X_val=bundle.X_val,
        y_val=bundle.y_val,
        X_test=bundle.X_test,
        y_test=bundle.y_test,
    )
    atomic_json(output_dir / "labels.json", {"labels": bundle.labels, "label_to_index": bundle.label_to_index})
    preprocess_config = {
        "seq_len": int(seq_len),
        "feature_dim": FEATURE_DIM,
        "feature_version": FEATURE_VERSION,
        "split_seed": int(seed),
        "test_size": float(test_size),
        "val_size": float(val_size),
        "sequence_handling": "linear resampling to seq_len; Masking(mask_value=0.0) handles all-zero frames",
        "augmentation": bundle.augmentation,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    atomic_json(output_dir / "preprocess_config.json", preprocess_config)
    atomic_json(output_dir / "split.json", bundle.split)

    def counts(y: np.ndarray) -> dict[str, int]:
        return {label: int(np.sum(y == index)) for index, label in enumerate(bundle.labels)}

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_dir": str(dataset_dir),
        "total_samples": len(samples),
        "num_classes": len(bundle.labels),
        "labels": bundle.labels,
        "class_counts": bundle.class_counts,
        "signers": bundle.signers,
        "issues": issues,
        "split": {
            "method": bundle.split["method"],
            "train_original": len(bundle.split["train_ids"]),
            "val": len(bundle.split["val_ids"]),
            "test": len(bundle.split["test_ids"]),
            "train_augmented": bundle.split["train_augmented_count"],
            "train_after_augmentation": counts(bundle.y_train),
            "val_counts": counts(bundle.y_val),
            "test_counts": counts(bundle.y_test),
            "warnings": bundle.warnings,
        },
        "arrays": {
            "X_train": list(bundle.X_train.shape),
            "X_val": list(bundle.X_val.shape),
            "X_test": list(bundle.X_test.shape),
            "feature_dim": FEATURE_DIM,
            "seq_len": int(seq_len),
        },
        "augmentation": bundle.augmentation,
        "ready_for_training": len(bundle.labels) >= 2 and min(bundle.class_counts.values()) >= 3,
    }
    atomic_json(output_dir / "dataset_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess SignVoice landmark samples into train/val/test arrays.")
    parser.add_argument("--dataset-dir", default="data/datasets")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--augment-copies", type=int, default=1)
    args = parser.parse_args()
    report = prepare_dataset(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        seq_len=args.seq_len,
        test_size=args.test_size,
        val_size=args.val_size,
        seed=args.seed,
        augment=not args.no_augment,
        augment_copies=args.augment_copies,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
