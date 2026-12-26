"""Shared pytest fixtures. All tests use an isolated temporary data directory."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import AppConfig  # noqa: E402
from app.main import create_app  # noqa: E402


@pytest.fixture
def config(tmp_path: Path) -> AppConfig:
    data_dir = tmp_path / "data"
    cfg = AppConfig(
        data_dir=data_dir,
        database_path=data_dir / "signvoice_test.db",
        dataset_dir=data_dir / "datasets",
        model_dir=data_dir / "trained_models",
        processed_dir=data_dir / "processed",
        frontend_dist=tmp_path / "missing_frontend",
        cors_origins=("http://localhost:5173",),
        log_level="WARNING",
        enable_docs=True,
    )
    cfg.ensure_directories()
    return cfg


@pytest.fixture
def app(config: AppConfig):
    return create_app(config)


@pytest.fixture
def client(app):
    with TestClient(app) as test_client:
        yield test_client
