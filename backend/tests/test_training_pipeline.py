"""Slow integration tests: real TensorFlow training on synthetic landmarks.

The synthetic signs are not ISL. These tests verify the ML pipeline, artifact
handling, API job orchestration and live inference wiring. They can take
20-60 seconds on CPU.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import AppConfig
from app.main import create_app
from helpers import build_synthetic_dataset, make_feature_sequence, make_frame
from ml.inference import (
    EVALUATION_FILENAME,
    LABELS_FILENAME,
    METADATA_FILENAME,
    METRICS_FILENAME,
    MODEL_FILENAME,
    PREPROCESS_FILENAME,
    ModelService,
)
from ml.landmarks import FEATURE_DIM


@pytest.fixture(scope="module")
def trained_stack(tmp_path_factory):
    root = tmp_path_factory.mktemp("trained_stack")
    data_dir = root / "data"
    cfg = AppConfig(
        data_dir=data_dir,
        database_path=data_dir / "signvoice_test.db",
        dataset_dir=data_dir / "datasets",
        model_dir=data_dir / "trained_models",
        processed_dir=data_dir / "processed",
        frontend_dist=root / "missing_frontend",
        cors_origins=("http://localhost:5173",),
        log_level="ERROR",
        enable_docs=True,
    )
    cfg.ensure_directories()
    # 4 signers x 2 synthetic classes x 3 samples = 24 samples.
    total = build_synthetic_dataset(cfg.dataset_dir, samples_per_signer_per_label=3)
    assert total == 24

    app = create_app(cfg)
    with TestClient(app) as client:
        response = client.post(
            "/api/model/train",
            json={"epochs": 8, "batch_size": 8, "seq_len": 12, "augment": True, "augment_copies": 1},
        )
        assert response.status_code == 202, response.text
        started = response.json()
        assert started["status"] == "running"
        job = started
        deadline = time.time() + 240
        while time.time() < deadline:
            job = client.get("/api/training/status").json()
            if job["status"] in {"succeeded", "failed", "cancelled"}:
                break
            time.sleep(0.25)
        assert job["status"] == "succeeded", f"Training did not succeed: {job.get('error') or job}"
        yield {"app": app, "client": client, "config": cfg, "job": job}


def test_training_job_succeeds_and_saves_real_artifacts(trained_stack):
    job = trained_stack["job"]
    config = trained_stack["config"]
    assert job["progress"] == 100.0
    assert job["stage"] == "complete"
    assert job["error"] is None
    assert 0.0 <= job["result"]["accuracy"] <= 1.0
    assert 0.0 <= job["result"]["macro_f1"] <= 1.0
    assert job["result"]["model_loaded"] is True
    assert job["result"]["labels"] == ["HELLO", "WATER"]
    assert job["result"]["epochs_completed"] >= 1
    assert any(log["stage"] == "training" for log in job["logs"])
    assert any(log["stage"] == "complete" for log in job["logs"])
    assert job["metrics"] is not None and "val_accuracy" in job["metrics"]

    model_dir: Path = config.model_dir
    for name in (MODEL_FILENAME, LABELS_FILENAME, PREPROCESS_FILENAME, METRICS_FILENAME, METADATA_FILENAME):
        assert (model_dir / name).is_file(), f"Missing artifact {name}"

    metadata = json.loads((model_dir / METADATA_FILENAME).read_text(encoding="utf-8"))
    metrics = json.loads((model_dir / METRICS_FILENAME).read_text(encoding="utf-8"))
    preprocess = json.loads((model_dir / PREPROCESS_FILENAME).read_text(encoding="utf-8"))
    labels_doc = json.loads((model_dir / LABELS_FILENAME).read_text(encoding="utf-8"))

    assert metadata["labels"] == ["HELLO", "WATER"]
    assert labels_doc["label_to_index"] == {"HELLO": 0, "WATER": 1}
    assert metadata["seq_len"] == 12
    assert preprocess["seq_len"] == 12
    assert preprocess["feature_dim"] == FEATURE_DIM
    assert metadata["split"]["method"] == "group_signer_id"

    train_ids = set(metadata["split"]["train_ids"])
    val_ids = set(metadata["split"]["val_ids"])
    test_ids = set(metadata["test_sample_ids"])
    assert train_ids and val_ids and test_ids
    assert not (train_ids & val_ids) and not (train_ids & test_ids) and not (val_ids & test_ids)
    assert len(train_ids) + len(val_ids) + len(test_ids) == 24

    train_groups = set(metadata["split"]["train_groups"])
    val_groups = set(metadata["split"]["val_groups"])
    test_groups = set(metadata["split"]["test_groups"])
    assert not (train_groups & val_groups)
    assert not (train_groups & test_groups)
    assert not (val_groups & test_groups)
    assert metadata["split"]["warnings"] == []
    assert metadata["dataset"]["augmentation"]["enabled"] is True
    assert metadata["dataset"]["augmentation"]["applied_to"] == "training split only"

    assert metrics["accuracy"] == pytest.approx(metadata["test_accuracy"])
    assert metrics["macro_f1"] == pytest.approx(metadata["test_macro_f1"])
    assert metrics["labels"] == ["HELLO", "WATER"]
    assert metrics["num_samples"] == len(test_ids)
    assert set(metrics["per_class"].keys()) == {"HELLO", "WATER"}
    for label in metrics["labels"]:
        assert 0.0 <= metrics["per_class"][label]["precision"] <= 1.0
        assert 0.0 <= metrics["per_class"][label]["recall"] <= 1.0
        assert 0.0 <= metrics["per_class"][label]["f1_score"] <= 1.0
    matrix = np.array(metrics["confusion_matrix"])
    assert matrix.shape == (2, 2)
    assert int(matrix.sum()) == len(test_ids)
    assert set(metrics["classification_report"].keys()) >= {"HELLO", "WATER", "macro avg", "weighted avg"}


def test_model_status_and_live_prediction(trained_stack):
    client = trained_stack["client"]
    status = client.get("/api/model/status").json()
    assert status["trained"] is True
    assert status["loaded"] is True
    assert status["labels"] == ["HELLO", "WATER"]
    assert status["seq_len"] == 12
    assert status["model_type"] == "LSTM"
    assert status["message"] == "Model ready"
    assert status["metrics"]["accuracy"] is not None
    assert status["trained_at"]

    services = trained_stack["app"].state.services
    assert services.model.status()["trained"] is True
    sequence = np.asarray(make_feature_sequence("WATER", 30), dtype=np.float32)
    assert sequence.shape == (30, FEATURE_DIM)
    prediction = services.model.predict(sequence)
    assert prediction["label"] in {"HELLO", "WATER"}
    assert set(prediction["labels"]) == {"HELLO", "WATER"}
    assert 0.0 <= prediction["confidence"] <= 1.0
    assert sum(prediction["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
    assert len(prediction["top_k"]) == 2
    assert prediction["seq_len"] == 12

    batch = services.model.predict_batch(np.stack([sequence, sequence]))
    assert batch.shape == (2, 2)
    assert np.allclose(batch.sum(axis=1), 1.0, atol=1e-4)

    with pytest.raises(ValueError):
        services.model.predict(np.zeros((30, 10), dtype=np.float32))


def test_untrained_model_service_reports_clear_error(tmp_path):
    service = ModelService(tmp_path / "no_model_here")
    status = service.status()
    assert status["trained"] is False
    assert status["message"] == "Model not trained"
    with pytest.raises(Exception, match="Model not trained"):
        service.predict(np.zeros((12, FEATURE_DIM), dtype=np.float32))


def test_evaluate_endpoint_and_saved_evaluation(trained_stack):
    client = trained_stack["client"]
    config = trained_stack["config"]
    metadata = json.loads((config.model_dir / METADATA_FILENAME).read_text(encoding="utf-8"))
    response = client.post("/api/model/evaluate")
    assert response.status_code == 200
    metrics = response.json()
    assert metrics["num_samples"] == len(metadata["test_sample_ids"])
    assert metrics["accuracy"] == pytest.approx(metadata["test_accuracy"], abs=1e-6)
    assert metrics["macro_f1"] == pytest.approx(metadata["test_macro_f1"], abs=1e-6)
    assert metrics["missing_test_samples"] == []
    assert np.array(metrics["confusion_matrix"]).shape == (2, 2)
    assert (config.model_dir / EVALUATION_FILENAME).is_file()


def test_trained_signs_and_websocket_loaded_status(trained_stack):
    client = trained_stack["client"]
    library = client.get("/api/signs").json()
    by_label = {item["label"]: item for item in library["items"]}
    assert library["trained_count"] == 2
    for label in ("HELLO", "WATER"):
        assert by_label[label]["trained"] is True
        assert by_label[label]["recognition_supported"] is True
        assert by_label[label]["status"] == "ready"
        assert by_label[label]["sample_count"] == 12
    assert by_label["FOOD"]["trained"] is False
    assert by_label["FOOD"]["status"] == "no_data"

    with client.websocket_connect("/ws/recognition") as websocket:
        status = websocket.receive_json()
        assert status["type"] == "status"
        assert status["model_loaded"] is True
        assert status["labels"] == ["HELLO", "WATER"]
        assert status["seq_len"] == 12
        assert status["config"]["seq_len"] == 12
        # The recognizer accepts the sequence length of the trained model.
        for _ in range(12):
            websocket.send_json({"type": "frame", "frame": make_frame("HELLO", t=1.0)})
            update = websocket.receive_json()
            assert update["type"] == "prediction"
            assert update["model_loaded"] is True
            assert update["buffer_size"] == 12
        assert update["buffer_fill"] == 12
        # After the window is full, real model probabilities must produce a prediction.
        for index in range(8):
            websocket.send_json({"type": "frame", "frame": make_frame("HELLO", t=2.0 + index * 0.2)})
            update = websocket.receive_json()
        assert update["prediction"] in {"HELLO", "WATER"}
        assert 0.0 <= update["confidence"] <= 1.0
