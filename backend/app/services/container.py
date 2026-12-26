"""Composition root for backend services."""

from __future__ import annotations

from dataclasses import dataclass

from ml.inference import ModelService

from ..config import AppConfig
from ..database.db import Database
from .dataset_service import DatasetService
from .history_service import HistoryService
from .settings_service import SettingsService
from .sign_service import SignService
from .training_service import TrainingService


@dataclass
class Services:
    config: AppConfig
    db: Database
    history: HistoryService
    settings: SettingsService
    model: ModelService
    signs: SignService
    dataset: DatasetService
    training: TrainingService


def build_services(config: AppConfig) -> Services:
    config.ensure_directories()
    db = Database(config.database_path)
    history = HistoryService(db)
    settings = SettingsService(db)
    model = ModelService(config.model_dir)
    dataset = DatasetService(config)
    signs = SignService(config, db, model)
    training = TrainingService(config, model)
    return Services(
        config=config,
        db=db,
        history=history,
        settings=settings,
        model=model,
        signs=signs,
        dataset=dataset,
        training=training,
    )


__all__ = ["Services", "build_services"]
