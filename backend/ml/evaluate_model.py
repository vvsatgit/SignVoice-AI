"""Offline evaluation: metrics, confusion matrix and per-class report."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import precision_recall_fscore_support

from .dataset import load_samples_with_issues, sequences_for_sample_ids
from .inference import (
    EVALUATION_FILENAME,
    LABELS_FILENAME,
    METADATA_FILENAME,
    MODEL_FILENAME,
    PREPROCESS_FILENAME,
    _read_json,
    atomic_json,
)


def compute_metrics(y_true: np.ndarray, probabilities: np.ndarray, labels: list[str]) -> dict[str, Any]:
    """Compute accuracy, confusion matrix and per-class precision/recall/F1."""
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    probs = np.asarray(probabilities, dtype=np.float32)
    if probs.ndim != 2 or probs.shape[1] != len(labels):
        raise ValueError("Probability matrix does not match label count.")
    if probs.shape[0] != y_true.shape[0]:
        raise ValueError("X and y have different numbers of samples.")
    if y_true.size == 0:
        raise ValueError("No samples to evaluate.")
    y_pred = np.argmax(probs, axis=1)
    class_indices = list(range(len(labels)))
    matrix = confusion_matrix(y_true, y_pred, labels=class_indices)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=class_indices, zero_division=0
    )
    per_class = {
        label: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1_score": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(labels)
    }
    report = classification_report(
        y_true,
        y_pred,
        labels=class_indices,
        target_names=labels,
        zero_division=0,
        output_dict=True,
    )
    macro = precision_recall_fscore_support(
        y_true, y_pred, labels=class_indices, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        y_true, y_pred, labels=class_indices, average="weighted", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "per_class": per_class,
        "confusion_matrix": matrix.astype(int).tolist(),
        "labels": list(labels),
        "classification_report": report,
        "num_samples": int(y_true.size),
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def evaluate_predictions(model: Any, X: np.ndarray, y: np.ndarray, labels: list[str]) -> dict[str, Any]:
    """Run the model on X and compute metrics."""
    probabilities = model.predict(np.asarray(X, dtype=np.float32), verbose=0)
    return compute_metrics(np.asarray(y, dtype=np.int64), probabilities, labels)


def evaluate_saved_model(
    model_dir: str | Path,
    dataset_dir: str | Path,
    *,
    write_evaluation: bool = True,
) -> dict[str, Any]:
    """Evaluate saved model artifacts on the exact test sample IDs used in training."""
    from tensorflow import keras

    model_dir = Path(model_dir)
    dataset_dir = Path(dataset_dir)
    for name in (MODEL_FILENAME, LABELS_FILENAME, METADATA_FILENAME, PREPROCESS_FILENAME):
        if not (model_dir / name).exists():
            raise FileNotFoundError(f"Model artifact missing: {name}. Train the model first.")
    labels_doc = _read_json(model_dir / LABELS_FILENAME)
    metadata = _read_json(model_dir / METADATA_FILENAME)
    preprocess = _read_json(model_dir / PREPROCESS_FILENAME)
    labels = [str(label) for label in labels_doc["labels"]]
    label_to_index = {label: index for index, label in enumerate(labels)}
    test_ids = list(metadata.get("test_sample_ids") or metadata.get("split", {}).get("test_ids") or [])
    if not test_ids:
        raise ValueError("Model metadata does not contain test sample IDs. Retrain the model.")
    samples, issues = load_samples_with_issues(dataset_dir)
    X, y, missing = sequences_for_sample_ids(
        samples,
        test_ids,
        label_to_index=label_to_index,
        seq_len=int(preprocess["seq_len"]),
    )
    model = keras.models.load_model(model_dir / MODEL_FILENAME, compile=False)
    metrics = evaluate_predictions(model, X, y, labels)
    metrics["split_method"] = metadata.get("split", {}).get("method")
    metrics["missing_test_samples"] = missing
    metrics["dataset_issues"] = issues
    if write_evaluation:
        atomic_json(model_dir / EVALUATION_FILENAME, metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the saved SignVoice LSTM model.")
    parser.add_argument("--model-dir", default="data/trained_models", help="Directory containing model artifacts.")
    parser.add_argument("--dataset-dir", default="data/datasets", help="Directory containing collected samples.")
    parser.add_argument("--no-write", action="store_true", help="Do not write evaluation.json.")
    args = parser.parse_args()
    metrics = evaluate_saved_model(args.model_dir, args.dataset_dir, write_evaluation=not args.no_write)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
