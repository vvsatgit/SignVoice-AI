"""Background training job manager with real progress and logs."""

from __future__ import annotations

import copy
import logging
import threading
import uuid
from datetime import datetime, timezone
from typing import Any

from ml.dataset import MIN_SAMPLES_PER_CLASS, dataset_stats
from ml.inference import ModelService
from ml.train_model import TrainingCancelled, train_model

from ..config import AppConfig
from ..utils.exceptions import TrainingBusyError

logger = logging.getLogger("signvoice.training")
MAX_LOGS = 250


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TrainingService:
    def __init__(self, config: AppConfig, model_service: ModelService) -> None:
        self.config = config
        self.model_service = model_service
        self._lock = threading.RLock()
        self._cancel_event: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._state: dict[str, Any] = {
            "job_id": None,
            "status": "idle",
            "progress": 0.0,
            "stage": "idle",
            "message": "No training job has run yet.",
            "logs": [],
            "epoch": 0,
            "total_epochs": 0,
            "metrics": None,
            "result": None,
            "error": None,
            "params": None,
            "started_at": None,
            "finished_at": None,
        }

    # ------------------------------------------------------------------- state
    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._state)

    def _validate_dataset(self, collection="all") -> dict[str, Any]:
        stats = dataset_stats(self.config.dataset_dir, collection)
        per_label: dict[str, int] = stats["per_label"]
        if len(per_label) < 2:
            raise ValueError(
                "At least two different signs are needed to train a classifier. "
                "Collect samples for two or more signs first."
            )
        insufficient = {
            label: count for label, count in per_label.items() if count < MIN_SAMPLES_PER_CLASS
        }
        if insufficient:
            details = ", ".join(f"{label} ({count})" for label, count in sorted(insufficient.items()))
            raise ValueError(
                f"Each sign needs at least {MIN_SAMPLES_PER_CLASS} samples before training. "
                f"Not enough samples for: {details}."
            )
        return stats

    def start(self, params: dict[str, Any]) -> dict[str, Any]:
        """Validate the dataset and start training in a background thread."""
        self._validate_dataset(params.get("collection","all"))
        with self._lock:
            if self._state["status"] == "running":
                raise TrainingBusyError("A training job is already running. Wait for it to finish.")
            cancel_event = threading.Event()
            job_id = uuid.uuid4().hex[:12]
            self._cancel_event = cancel_event
            self._state = {
                "job_id": job_id,
                "status": "running",
                "progress": 0.0,
                "stage": "queued",
                "message": "Training job queued.",
                "logs": [
                    {
                        "time": _now(),
                        "stage": "queued",
                        "progress": 0.0,
                        "message": "Training job queued.",
                    }
                ],
                "epoch": 0,
                "total_epochs": int(params.get("epochs", 40)),
                "metrics": None,
                "result": None,
                "error": None,
                "params": dict(params),
                "started_at": _now(),
                "finished_at": None,
            }
            thread = threading.Thread(
                target=self._run,
                args=(job_id, dict(params), cancel_event),
                name=f"signvoice-training-{job_id}",
                daemon=True,
            )
            self._thread = thread
            thread.start()
            return copy.deepcopy(self._state)

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            if self._state["status"] != "running" or self._cancel_event is None:
                return copy.deepcopy(self._state)
            self._cancel_event.set()
            self._state["message"] = "Cancellation requested. The job stops after the current epoch."
            self._append_log("cancelling", self._state["progress"], self._state["message"])
            return copy.deepcopy(self._state)

    def is_running(self) -> bool:
        with self._lock:
            return self._state["status"] == "running"

    # ----------------------------------------------------------------- execution
    def _append_log(self, stage: str, progress: float, message: str) -> None:
        logs = self._state["logs"]
        logs.append({"time": _now(), "stage": stage, "progress": float(progress), "message": message})
        if len(logs) > MAX_LOGS:
            del logs[: len(logs) - MAX_LOGS]

    def _on_progress(self, payload: dict[str, Any]) -> None:
        with self._lock:
            if self._state["status"] != "running":
                return
            progress = float(payload.get("progress", self._state["progress"]))
            stage = str(payload.get("stage", self._state["stage"]))
            message = str(payload.get("message") or "")
            self._state["progress"] = round(min(max(progress, 0.0), 100.0), 1)
            self._state["stage"] = stage
            if message:
                self._state["message"] = message
                self._append_log(stage, self._state["progress"], message)
            if payload.get("epoch") is not None:
                self._state["epoch"] = int(payload["epoch"])
            if payload.get("total_epochs") is not None:
                self._state["total_epochs"] = int(payload["total_epochs"])
            if payload.get("metrics") is not None:
                self._state["metrics"] = payload["metrics"]

    def _run(self, job_id: str, params: dict[str, Any], cancel_event: threading.Event) -> None:
        try:
            result = train_model(
                dataset_dir=self.config.dataset_dir,
                output_dir=self.config.model_dir,
                collection=params.get("collection","all"),
                epochs=int(params.get("epochs", 40)),
                batch_size=int(params.get("batch_size", 32)),
                seq_len=int(params.get("seq_len", 30)),
                augment=bool(params.get("augment", True)),
                augment_copies=int(params.get("augment_copies", 1)),
                progress_callback=self._on_progress,
                should_cancel=cancel_event.is_set,
            )
            # Make the new artifacts visible to prediction immediately.
            loaded = self.model_service.reload()
            with self._lock:
                self._state["progress"] = 100.0
                self._state["stage"] = "complete"
                self._state["status"] = "succeeded"
                self._state["finished_at"] = _now()
                self._state["result"] = {
                    "accuracy": result["metrics"]["accuracy"],
                    "macro_f1": result["metrics"]["macro_f1"],
                    "epochs_completed": result["metadata"]["epochs_completed"],
                    "labels": result["metadata"]["labels"],
                    "trained_at": result["metadata"]["trained_at"],
                    "model_loaded": loaded,
                }
                self._state["message"] = (
                    f"Training complete. Test accuracy {result['metrics']['accuracy']:.2%}, "
                    f"macro F1 {result['metrics']['macro_f1']:.2%}."
                )
                self._append_log("complete", 100.0, self._state["message"])
        except TrainingCancelled as exc:
            logger.info("Training job %s cancelled: %s", job_id, exc)
            with self._lock:
                self._state["status"] = "cancelled"
                self._state["stage"] = "cancelled"
                self._state["finished_at"] = _now()
                self._state["message"] = "Training cancelled. The previous model, if any, was kept."
                self._append_log("cancelled", self._state["progress"], self._state["message"])
        except Exception as exc:  # noqa: BLE001 - job failure is reported to the UI
            logger.exception("Training job %s failed", job_id)
            with self._lock:
                self._state["status"] = "failed"
                self._state["stage"] = "failed"
                self._state["finished_at"] = _now()
                self._state["error"] = str(exc) or type(exc).__name__
                self._state["message"] = f"Training failed: {self._state['error']}"
                self._append_log("failed", self._state["progress"], self._state["message"])
        finally:
            with self._lock:
                if self._state.get("job_id") == job_id:
                    self._cancel_event = None


__all__ = ["TrainingService"]
