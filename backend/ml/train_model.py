"""Train the SignVoice temporal LSTM classifier from collected landmark samples."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .dataset import build_dataset, load_samples_with_issues
from .evaluate_model import compute_metrics
from .inference import (
    EVALUATION_FILENAME,
    HISTORY_FILENAME,
    LABELS_FILENAME,
    METADATA_FILENAME,
    METRICS_FILENAME,
    MODEL_FILENAME,
    PREPROCESS_FILENAME,
    atomic_json,
)
from .landmarks import FEATURE_DIM, FEATURE_VERSION, SEQ_LEN, TARGET_FPS
from .model import build_model, set_global_seed

ProgressCallback = Callable[[dict[str, Any]], None]

DEFAULT_EPOCHS = 40
DEFAULT_BATCH_SIZE = 32
DEFAULT_SEED = 42
DEFAULT_PATIENCE = 8


class TrainingCancelled(RuntimeError):
    """Raised when a training job is cancelled by the user."""


def _emit(callback: ProgressCallback | None, **payload: Any) -> None:
    if callback is not None:
        callback(payload)


def _build_metrics(history: dict[str, list[float]], best_val_accuracy: float | None) -> dict[str, Any]:
    rounds: list[dict[str, Any]] = []
    epochs = len(history.get("loss", []))
    for index in range(epochs):
        rounds.append(
            {
                "epoch": index + 1,
                "loss": float(history["loss"][index]),
                "accuracy": float(history["accuracy"][index]),
                "val_loss": float(history["val_loss"][index]),
                "val_accuracy": float(history["val_accuracy"][index]),
            }
        )
    return {"epochs": rounds, "best_val_accuracy": best_val_accuracy}


def train_model(
    *,
    dataset_dir: str | Path,
    output_dir: str | Path,
    collection: str = "all",
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seq_len: int = SEQ_LEN,
    seed: int = DEFAULT_SEED,
    augment: bool = True,
    augment_copies: int = 1,
    patience: int = DEFAULT_PATIENCE,
    learning_rate: float = 0.001,
    progress_callback: ProgressCallback | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Train, evaluate and save the model. Returns saved metadata and test metrics.

    Artifacts are written first to a temporary directory and moved into
    `output_dir` only after training and evaluation succeed. A failed run
    therefore does not corrupt an existing working model.
    """
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    if epochs < 1 or epochs > 300:
        raise ValueError("epochs must be between 1 and 300.")
    if batch_size < 1 or batch_size > 1024:
        raise ValueError("batch_size must be between 1 and 1024.")
    if seq_len < 8 or seq_len > 120:
        raise ValueError("seq_len must be between 8 and 120.")
    if augment_copies < 0 or augment_copies > 5:
        raise ValueError("augment_copies must be between 0 and 5.")

    _emit(progress_callback, stage="loading", progress=2, message="Loading landmark samples...")
    samples, issues = load_samples_with_issues(dataset_dir)
    if collection != "all":
        samples = [s for s in samples if (s.source=="INCLUDE") == (collection=="include")]
    if should_cancel and should_cancel():
        raise TrainingCancelled("Training cancelled.")
    if not samples:
        raise ValueError("No usable samples found. Record signs on the Sign Training page first.")

    _emit(progress_callback, stage="preparing", progress=5, message="Validating dataset and creating splits...")
    # Import TensorFlow only after data validation so clear data errors appear fast.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    from tensorflow import keras

    set_global_seed(seed)
    bundle = build_dataset(
        samples,
        seq_len=seq_len,
        seed=seed,
        augment=augment,
        augment_copies=augment_copies,
    )
    if len(bundle.labels) < 2:
        raise ValueError("At least two signs are required to train a classifier.")
    _emit(
        progress_callback,
        stage="preparing",
        progress=8,
        message=(
            f"Prepared {len(samples)} samples across {len(bundle.labels)} signs. "
            f"Split method: {bundle.split['method']}."
        ),
        dataset={
            "total_samples": len(samples),
            "labels": bundle.labels,
            "class_counts": bundle.class_counts,
            "split": bundle.split,
            "augmentation": bundle.augmentation,
        },
    )
    if should_cancel and should_cancel():
        raise TrainingCancelled("Training cancelled.")

    effective_batch = max(1, min(int(batch_size), int(len(bundle.X_train))))
    _emit(progress_callback, stage="building", progress=10, message="Building LSTM model...")
    model = build_model(
        seq_len=seq_len,
        feature_dim=FEATURE_DIM,
        num_classes=len(bundle.labels),
        learning_rate=learning_rate,
    )

    class _ProgressCallback(keras.callbacks.Callback):
        def on_train_begin(self, logs: dict | None = None) -> None:
            _emit(
                progress_callback,
                stage="training",
                progress=12,
                message="Training started.",
                epoch=0,
                total_epochs=epochs,
            )

        def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
            if should_cancel and should_cancel():
                raise TrainingCancelled("Training cancelled.")
            values = {key: float(value) for key, value in (logs or {}).items()}
            fraction = (epoch + 1) / epochs
            _emit(
                progress_callback,
                stage="training",
                progress=round(12 + fraction * 72, 1),
                message=(
                    f"Epoch {epoch + 1}/{epochs} - "
                    f"loss {values.get('loss', 0):.4f}, accuracy {values.get('accuracy', 0):.4f}, "
                    f"val_loss {values.get('val_loss', 0):.4f}, val_accuracy {values.get('val_accuracy', 0):.4f}"
                ),
                epoch=epoch + 1,
                total_epochs=epochs,
                metrics=values,
            )

    temp_dir = output_dir / f".training-{uuid.uuid4().hex[:8]}"
    temp_dir.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=.5, patience=4, min_lr=.00002),
        keras.callbacks.CSVLogger(str(temp_dir / "epochs.csv")),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=int(patience),
            restore_best_weights=True,
            verbose=0,
        ),
        keras.callbacks.ModelCheckpoint(
            # Keras formats the entire path with str.format at each epoch.
            filepath=str(temp_dir / "checkpoint.keras").replace("{", "{{").replace("}", "}}"),
            monitor="val_loss",
            save_best_only=True,
            verbose=0,
        ),
        _ProgressCallback(),
    ]

    started = time.time()
    try:
        history_obj = model.fit(
            bundle.X_train,
            bundle.y_train,
            validation_data=(bundle.X_val, bundle.y_val),
            epochs=int(epochs),
            batch_size=effective_batch,
            class_weight={i: float(np.sqrt(len(bundle.y_train)/(len(bundle.labels)*n)))
                          for i,n in enumerate(np.bincount(bundle.y_train)) if n},
            shuffle=True,
            verbose=0,
            callbacks=callbacks,
        )
        history = {key: [float(v) for v in values] for key, values in history_obj.history.items()}
        if should_cancel and should_cancel():
            raise TrainingCancelled("Training cancelled.")
        epochs_completed = len(history.get("loss", []))
        valid_val = [float(v) for v in history.get("val_accuracy", [])]
        best_val_accuracy = max(valid_val) if valid_val else None

        _emit(progress_callback, stage="evaluating", progress=88, message="Evaluating on the held-out test split...")
        test_probabilities = model.predict(bundle.X_test, verbose=0)
        test_metrics = compute_metrics(bundle.y_test, test_probabilities, bundle.labels)

        _emit(progress_callback, stage="saving", progress=94, message="Saving model artifacts...")
        history_summary = _build_metrics(history, best_val_accuracy)
        trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        metadata: dict[str, Any] = {
            "collection": collection,
            "model_name": "SignVoice LSTM",
            "model_type": "LSTM",
            "version": trained_at,
            "trained_at": trained_at,
            "tensorflow_version": tf.__version__,
            "keras_version": getattr(keras, "__version__", None),
            "seq_len": int(seq_len),
            "feature_dim": FEATURE_DIM,
            "feature_version": FEATURE_VERSION,
            "target_fps": TARGET_FPS,
            "num_classes": len(bundle.labels),
            "labels": bundle.labels,
            "epochs_requested": int(epochs),
            "epochs_completed": int(epochs_completed),
            "batch_size": int(effective_batch),
            "learning_rate": float(learning_rate),
            "seed": int(seed),
            "early_stopping_patience": int(patience),
            "training_seconds": round(time.time() - started, 2),
            "test_accuracy": float(test_metrics["accuracy"]),
            "test_macro_f1": float(test_metrics["macro_f1"]),
            "dataset": {
                "total_samples": len(samples),
                "classes": bundle.class_counts,
                "signers": bundle.signers,
                "augmentation": bundle.augmentation,
                "issues": issues,
            },
            "split": bundle.split,
            "test_sample_ids": bundle.split["test_ids"],
            "validation_sample_ids": bundle.split["val_ids"],
            "train_sample_ids": bundle.split["train_ids"],
            "warnings": bundle.warnings,
            "architecture": [
                {"layer": "Masking", "note": "mask_value=0.0"},
                {"layer": "LSTM", "units": 128, "return_sequences": True, "dropout": 0.2},
                {"layer": "Dropout", "rate": 0.3},
                {"layer": "LSTM", "units": 64, "dropout": 0.2},
                {"layer": "Dropout", "rate": 0.3},
                {"layer": "Dense", "units": 64, "activation": "relu"},
                {"layer": "Dropout", "rate": 0.2},
                {"layer": "Dense", "units": len(bundle.labels), "activation": "softmax"},
            ],
        }
        metadata["architecture"] = [layer.get_config() | {"layer": type(layer).__name__}
                                    for layer in model.layers]
        metadata["gpu_count"] = len(tf.config.list_physical_devices("GPU"))
        metadata["projection"] = "hands + pose" if len(bundle.labels)>=50 else "hands + pose + face"
        labels_doc = {"labels": bundle.labels, "label_to_index": bundle.label_to_index}
        preprocess_config = {
            "seq_len": int(seq_len),
            "feature_dim": FEATURE_DIM,
            "feature_version": FEATURE_VERSION,
            "target_fps": TARGET_FPS,
            "normalization": "per-hand wrist-centred radius scaling; shoulder-centred pose and face; missing blocks zeroed",
            "sequence_handling": "linear resampling to seq_len; missing landmarks zero-filled",
            "projection": metadata["projection"],
            "input_layout": {
                "left_hand": [0, 64],
                "right_hand": [64, 128],
                "pose": [128, 150],
                "face": [150, 178],
            },
        }

        model.save(temp_dir / MODEL_FILENAME)
        atomic_json(temp_dir / LABELS_FILENAME, labels_doc)
        atomic_json(temp_dir / PREPROCESS_FILENAME, preprocess_config)
        atomic_json(temp_dir / METRICS_FILENAME, test_metrics)
        atomic_json(temp_dir / HISTORY_FILENAME, history_summary)
        atomic_json(temp_dir / METADATA_FILENAME, metadata)

        # Move all artifacts into place only after everything has been written.
        output_dir.mkdir(parents=True, exist_ok=True)
        artifacts = (
            "epochs.csv",
            MODEL_FILENAME,
            LABELS_FILENAME,
            PREPROCESS_FILENAME,
            METRICS_FILENAME,
            HISTORY_FILENAME,
            METADATA_FILENAME,
        )
        # Preserve previous runs before publishing any new files.
        previous = [output_dir / name for name in (*artifacts, EVALUATION_FILENAME, "checkpoint.keras")
                    if (output_dir / name).is_file()]
        if previous:
            archive = output_dir / "backups" / uuid.uuid4().hex
            archive.mkdir(parents=True)
            for source in previous:
                shutil.copy2(source, archive / source.name)
        for name in artifacts:
            os.replace(temp_dir / name, output_dir / name)
        for stale in (EVALUATION_FILENAME, "checkpoint.keras"):
            stale_path = output_dir / stale
            if stale_path.exists():
                stale_path.unlink()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    _emit(
        progress_callback,
        stage="complete",
        progress=100,
        message=(
            f"Training complete. Test accuracy {test_metrics['accuracy']:.2%}, "
            f"macro F1 {test_metrics['macro_f1']:.2%}."
        ),
        result={
            "accuracy": test_metrics["accuracy"],
            "macro_f1": test_metrics["macro_f1"],
            "epochs_completed": epochs_completed,
        },
    )
    return {"metadata": metadata, "metrics": test_metrics, "history": history_summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the SignVoice LSTM sign classifier.")
    parser.add_argument("--collection",choices=("all","include","local"),default="all")
    parser.add_argument("--dataset-dir", default="data/datasets", help="Directory with collected samples.")
    parser.add_argument("--output-dir", default="data/trained_models", help="Directory for model artifacts.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--no-augment", action="store_true", help="Disable training-split jitter augmentation.")
    parser.add_argument("--augment-copies", type=int, default=1)
    args = parser.parse_args()

    def on_progress(payload: dict[str, Any]) -> None:
        message = payload.get("message")
        if message:
            print(f"[{payload.get('progress', 0):>5}%] {message}", flush=True)

    result = train_model(
        dataset_dir=args.dataset_dir,
        collection=args.collection,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        seed=args.seed,
        augment=not args.no_augment,
        augment_copies=args.augment_copies,
        patience=args.patience,
        progress_callback=on_progress,
    )
    print(json.dumps(result["metrics"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
