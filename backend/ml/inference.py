"""Model artifact loading and prediction for SignVoice AI."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .landmarks import FEATURE_DIM, FEATURE_VERSION
from .preprocessing import resample_sequence

MODEL_FILENAME = "signvoice_lstm.keras"
LABELS_FILENAME = "labels.json"
METADATA_FILENAME = "metadata.json"
PREPROCESS_FILENAME = "preprocess_config.json"
METRICS_FILENAME = "metrics.json"
EVALUATION_FILENAME = "evaluation.json"
HISTORY_FILENAME = "training_history.json"

ARTIFACT_FILES = (
    MODEL_FILENAME,
    LABELS_FILENAME,
    METADATA_FILENAME,
    PREPROCESS_FILENAME,
    METRICS_FILENAME,
)


class ModelNotTrainedError(RuntimeError):
    """Raised when prediction is requested before a model has been trained."""


def _read_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object.")
    return data


def atomic_json(path: Path, data: dict[str, Any]) -> None:
    temp = path.with_name(path.name + ".tmp")
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
    temp.replace(path)


class ModelService:
    """Thread-safe loader and predictor for the saved LSTM artifacts."""

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir)
        self._lock = threading.RLock()
        self._model: Any = None
        self._labels: list[str] = []
        self._label_to_index: dict[str, int] = {}
        self._metadata: dict[str, Any] | None = None
        self._metrics: dict[str, Any] | None = None
        self._preprocess: dict[str, Any] | None = None
        self._signature: tuple | None = None
        self._load_error: str | None = None
        self._loaded = False

    # -------------------------------------------------------------- artifacts
    def _artifact_signature(self) -> tuple:
        parts: list[Any] = []
        for name in ARTIFACT_FILES:
            path = self.model_dir / name
            if path.exists():
                stat = path.stat()
                parts.append((name, stat.st_mtime_ns, stat.st_size))
            else:
                parts.append((name, None, None))
        return tuple(parts)

    def artifacts_exist(self) -> bool:
        return all((self.model_dir / name).exists() for name in ARTIFACT_FILES)

    def reload(self) -> bool:
        """Reload artifacts from disk when they changed. Returns True when loaded."""
        with self._lock:
            signature = self._artifact_signature()
            if signature == self._signature and (self._loaded or self._load_error):
                return self._loaded
            self._signature = signature
            self._loaded = False
            self._model = None
            self._labels = []
            self._label_to_index = {}
            self._metadata = None
            self._metrics = None
            self._preprocess = None
            self._load_error = None
            if not self.artifacts_exist():
                return False
            try:
                # Lazy import keeps server startup and non-ML tests light.
                from tensorflow import keras

                metadata = _read_json(self.model_dir / METADATA_FILENAME)
                labels_doc = _read_json(self.model_dir / LABELS_FILENAME)
                preprocess = _read_json(self.model_dir / PREPROCESS_FILENAME)
                metrics = _read_json(self.model_dir / METRICS_FILENAME)
                labels = [str(label) for label in labels_doc.get("labels", [])]
                if not labels:
                    raise ValueError("labels.json has no labels.")
                seq_len = int(preprocess.get("seq_len", metadata.get("seq_len", 0)))
                feature_dim = int(preprocess.get("feature_dim", metadata.get("feature_dim", 0)))
                if feature_dim != FEATURE_DIM:
                    raise ValueError(
                        f"Model expects {feature_dim} features but this application produces {FEATURE_DIM}. "
                        "Retrain the model with the current feature format."
                    )
                if seq_len < 1:
                    raise ValueError("Invalid sequence length in model configuration.")
                model = keras.models.load_model(self.model_dir / MODEL_FILENAME, compile=False)
                output_units = int(model.output_shape[-1])
                if output_units != len(labels):
                    raise ValueError(
                        f"Model outputs {output_units} classes but labels.json has {len(labels)} labels."
                    )
                import tensorflow as tf
                self._forward = tf.function(lambda x: model(x, training=False))
                self._model = model
                self._labels = labels
                self._label_to_index = {label: index for index, label in enumerate(labels)}
                self._metadata = metadata
                self._metrics = metrics
                self._preprocess = preprocess
                self._loaded = True
            except Exception as exc:  # noqa: BLE001 - surfaced in status and logs
                self._load_error = f"{type(exc).__name__}: {exc}"
                self._loaded = False
            return self._loaded

    def _ensure_loaded(self) -> None:
        with self._lock:
            signature = self._artifact_signature()
            if signature != self._signature:
                self.reload()
            if not self._loaded:
                if self._load_error:
                    raise RuntimeError(f"Saved model could not be loaded: {self._load_error}")
                raise ModelNotTrainedError(
                    "Model not trained. Collect landmark samples and train the model first."
                )

    # ----------------------------------------------------------------- status
    def status(self) -> dict[str, Any]:
        with self._lock:
            self.reload()
            trained = self._loaded
            if trained:
                message = "Model ready"
            elif self._load_error:
                message = f"Model files exist but could not be loaded: {self._load_error}"
            elif self.artifacts_exist():
                message = "Model artifacts are incomplete. Train the model again."
            else:
                message = "Model not trained"
            metadata = self._metadata or {}
            metrics = self._metrics or {}
            return {
                "trained": bool(trained),
                "loaded": bool(trained),
                "model_type": "LSTM",
                "model_name": metadata.get("model_name", "SignVoice LSTM"),
                "labels": list(self._labels),
                "num_classes": len(self._labels),
                "seq_len": int((self._preprocess or {}).get("seq_len", metadata.get("seq_len", 0)) or 0),
                "feature_dim": FEATURE_DIM,
                "feature_version": FEATURE_VERSION,
                "trained_at": metadata.get("trained_at"),
                "metrics": {
                    "accuracy": metrics.get("accuracy"),
                    "macro_f1": metrics.get("macro_f1"),
                    "weighted_f1": metrics.get("weighted_f1"),
                    "num_test_samples": metrics.get("num_samples"),
                },
                "metadata": metadata or None,
                "load_error": self._load_error,
                "message": message,
            }

    # -------------------------------------------------------------- prediction
    def predict(self, sequence: Any) -> dict[str, Any]:
        """Predict one sign from a (T, 178) landmark feature sequence."""
        with self._lock:
            self._ensure_loaded()
            arr = np.asarray(sequence, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] != FEATURE_DIM:
                raise ValueError(f"Expected a sequence with shape (T, {FEATURE_DIM}).")
            if not np.isfinite(arr).all():
                raise ValueError("Sequence contains NaN or infinite values.")
            seq_len = int(self._preprocess["seq_len"])  # type: ignore[index]
            if arr.shape[0] == 0:
                raise ValueError("Sequence is empty.")
            if arr.shape[0] != seq_len:
                arr = resample_sequence(arr, seq_len)
            probabilities = self._forward(arr[None, :, :]).numpy()[0]
            probabilities = np.asarray(probabilities, dtype=np.float32)
            if probabilities.shape[0] != len(self._labels):
                raise RuntimeError("Model output shape does not match labels.")
            total = float(probabilities.sum())
            if not np.isfinite(total) or total <= 0:
                probabilities = np.full(len(self._labels), 1.0 / len(self._labels), dtype=np.float32)
            else:
                probabilities = probabilities / total
            best = int(np.argmax(probabilities))
            order = np.argsort(probabilities)[::-1]
            top_k = [
                {"label": self._labels[int(index)], "confidence": round(float(probabilities[int(index)]), 4)}
                for index in order[: min(3, len(order))]
            ]
            return {
                "label": self._labels[best],
                "confidence": float(probabilities[best]),
                "probabilities": {
                    self._labels[index]: float(value) for index, value in enumerate(probabilities)
                },
                "top_k": top_k,
                "labels": list(self._labels),
                "seq_len": seq_len,
            }

    def predict_batch(self, sequences: Any) -> np.ndarray:
        """Return a probability matrix for an array shaped (N, seq_len, 178)."""
        with self._lock:
            self._ensure_loaded()
            arr = np.asarray(sequences, dtype=np.float32)
            if arr.ndim != 3 or arr.shape[2] != FEATURE_DIM:
                raise ValueError(f"Expected shape (N, T, {FEATURE_DIM}).")
            seq_len = int(self._preprocess["seq_len"])  # type: ignore[index]
            if arr.shape[1] != seq_len:
                arr = np.stack([resample_sequence(row, seq_len) for row in arr]).astype(np.float32)
            probabilities = self._model.predict(arr, verbose=0)
            probabilities = np.asarray(probabilities, dtype=np.float32)
            row_sums = probabilities.sum(axis=1, keepdims=True)
            row_sums[row_sums <= 0] = 1.0
            return probabilities / row_sums

    def evaluation_snapshot(self) -> tuple[Any, list[str], dict[str, Any]]:
        """Return (model, labels, metadata) for custom evaluation in a service."""
        with self._lock:
            self._ensure_loaded()
            return self._model, list(self._labels), dict(self._metadata or {})


__all__ = [
    "ARTIFACT_FILES",
    "EVALUATION_FILENAME",
    "HISTORY_FILENAME",
    "LABELS_FILENAME",
    "METADATA_FILENAME",
    "METRICS_FILENAME",
    "MODEL_FILENAME",
    "ModelNotTrainedError",
    "ModelService",
    "PREPROCESS_FILENAME",
    "atomic_json",
]
