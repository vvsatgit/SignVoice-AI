"""Dataset service: save, list, delete and summarise landmark samples."""

from __future__ import annotations

from typing import Any

from ml.dataset import (
    dataset_stats,
    delete_sample,
    list_samples,
    save_sample,
)
from ml.landmarks import normalise_frames

from ..config import AppConfig
from ..schemas.models import SampleCreate


class DatasetService:
    def __init__(self, config: AppConfig) -> None:
        self.config = config

    @property
    def dataset_dir(self):
        return self.config.dataset_dir

    def stats(self, collection="all") -> dict[str, Any]:
        return dataset_stats(self.dataset_dir, collection)

    def list_samples(self, label: str | None = None) -> list[dict[str, Any]]:
        return list_samples(self.dataset_dir, label)

    def add_sample(self, payload: SampleCreate) -> dict[str, Any]:
        frames = [frame.model_dump() for frame in payload.frames]
        features = normalise_frames(frames)
        record = save_sample(
            self.dataset_dir,
            label=payload.label,
            features=features,
            signer_id=payload.signer_id,
            session_id=payload.session_id,
            duration_ms=payload.duration_ms,
            frames_per_second=payload.frames_per_second,
            source="browser",
        )
        return record

    def delete_sample(self, sample_id: str) -> bool:
        return delete_sample(self.dataset_dir, sample_id)


__all__ = ["DatasetService"]
