"""Application configuration and filesystem paths."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class AppConfig:
    backend_dir: Path = BACKEND_DIR
    frontend_dist: Path = PROJECT_ROOT / "frontend" / "dist"
    data_dir: Path = BACKEND_DIR / "data"
    database_path: Path = BACKEND_DIR / "data" / "signvoice.db"
    dataset_dir: Path = BACKEND_DIR / "data" / "datasets"
    model_dir: Path = BACKEND_DIR / "data" / "trained_models"
    processed_dir: Path = BACKEND_DIR / "data" / "processed"
    cors_origins: tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    )
    log_level: str = "INFO"
    enable_docs: bool = True
    environment: str = "development"
    _extra: dict = field(default_factory=dict, repr=False)

    def ensure_directories(self) -> None:
        for folder in (self.data_dir, self.dataset_dir, self.model_dir, self.processed_dir):
            Path(folder).mkdir(parents=True, exist_ok=True)
        (self.dataset_dir / "samples").mkdir(parents=True, exist_ok=True)
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> "AppConfig":
        """Build configuration from environment variables with local defaults."""
        data_dir = Path(os.getenv("SIGNVOICE_DATA_DIR", str(BACKEND_DIR / "data"))).expanduser().resolve()
        database_path = Path(
            os.getenv("SIGNVOICE_DATABASE_PATH", str(data_dir / "signvoice.db"))
        ).expanduser().resolve()
        dataset_dir = Path(
            os.getenv("SIGNVOICE_DATASET_DIR", str(data_dir / "datasets"))
        ).expanduser().resolve()
        model_dir = Path(
            os.getenv("SIGNVOICE_MODEL_DIR", str(data_dir / "trained_models"))
        ).expanduser().resolve()
        processed_dir = Path(
            os.getenv("SIGNVOICE_PROCESSED_DIR", str(data_dir / "processed"))
        ).expanduser().resolve()
        frontend_dist = Path(
            os.getenv("SIGNVOICE_FRONTEND_DIST", str(PROJECT_ROOT / "frontend" / "dist"))
        ).expanduser().resolve()
        origins_raw = os.getenv("SIGNVOICE_CORS_ORIGINS", "")
        origins = tuple(item.strip() for item in origins_raw.split(",") if item.strip())
        if not origins:
            origins = cls.cors_origins
        config = cls(
            frontend_dist=frontend_dist,
            data_dir=data_dir,
            database_path=database_path,
            dataset_dir=dataset_dir,
            model_dir=model_dir,
            processed_dir=processed_dir,
            cors_origins=origins,
            log_level=os.getenv("SIGNVOICE_LOG_LEVEL", "INFO").upper(),
            enable_docs=_env_bool("SIGNVOICE_ENABLE_DOCS", True),
            environment=os.getenv("SIGNVOICE_ENV", "development"),
        )
        config.ensure_directories()
        return config


__all__ = ["AppConfig", "BACKEND_DIR", "PROJECT_ROOT"]
