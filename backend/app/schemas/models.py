"""Pydantic schemas for API requests and WebSocket frames."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HandFrame(BaseModel):
    model_config = ConfigDict(extra="ignore")

    label: str = Field(default="", max_length=16)
    landmarks: list[list[float]] = Field(default_factory=list, max_length=33)


class LandmarkFrame(BaseModel):
    """Raw landmarks for one video frame, as extracted in the browser."""

    model_config = ConfigDict(extra="ignore")

    hands: list[HandFrame] = Field(default_factory=list, max_length=4)
    pose: list[list[float]] = Field(default_factory=list, max_length=40)
    face: list[list[float]] = Field(default_factory=list, max_length=500)


class SampleCreate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    label: str = Field(min_length=1, max_length=30)
    signer_id: str = Field(default="anonymous", max_length=64)
    session_id: str | None = Field(default=None, max_length=64)
    frames: list[LandmarkFrame] = Field(min_length=8, max_length=300)
    duration_ms: float | None = Field(default=None, ge=0, le=600_000)
    frames_per_second: float = Field(default=12.0, gt=0, le=60)


class SampleResponse(BaseModel):
    sample: dict
    stats: dict


class SignCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=30)
    meaning: str = Field(min_length=2, max_length=300)
    category: str | None = Field(default=None, max_length=40)
    reference_media: str | None = Field(default=None, max_length=500)


class SentenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tokens: list[str] = Field(default_factory=list, max_length=50)
    language: Literal["en", "ta"] = "en"


class HistoryCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tokens: list[str] = Field(default_factory=list, max_length=50)
    generated_sentence: str = Field(default="", max_length=1000)
    final_sentence: str = Field(min_length=1, max_length=1000)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    language: Literal["en", "ta"] = "en"

    @field_validator("final_sentence")
    @classmethod
    def final_sentence_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Final sentence cannot be empty.")
        return cleaned


class HistoryUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    final_sentence: str | None = Field(default=None, min_length=1, max_length=1000)
    language: Literal["en", "ta"] | None = None

    @field_validator("final_sentence")
    @classmethod
    def updated_sentence_not_blank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Final sentence cannot be empty.")
        return cleaned


class TrainingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    collection: Literal["all","include","local"] = "all"
    epochs: int = Field(default=40, ge=1, le=200)
    batch_size: int = Field(default=32, ge=1, le=256)
    seq_len: int = Field(default=30, ge=8, le=120)
    augment: bool = True
    augment_copies: int = Field(default=1, ge=0, le=5)


class SettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    voice: str | None = Field(default=None, max_length=200)
    speech_rate: float | None = Field(default=None, ge=0.5, le=2.0)
    volume: float | None = Field(default=None, ge=0.0, le=1.0)
    auto_speak: bool | None = None
    confidence_threshold: float | None = Field(default=None, ge=0.3, le=0.99)
    camera_device_id: str | None = Field(default=None, max_length=300)
    show_hands: bool | None = None
    show_pose: bool | None = None
    show_face: bool | None = None
    language: Literal["en", "ta"] | None = None
    theme: Literal["dark", "light"] | None = None
    save_history: bool | None = None
    sentence_pause_seconds: float | None = Field(default=None, ge=1.0, le=6.0)
    min_stable_seconds: float | None = Field(default=None, ge=0.2, le=2.0)
    release_seconds: float | None = Field(default=None, ge=0.2, le=2.0)
    smoothing_window: int | None = Field(default=None, ge=1, le=15)

    @field_validator("camera_device_id", "voice")
    @classmethod
    def strip_text(cls, value: str | None) -> str | None:
        return value.strip() if isinstance(value, str) else value


__all__ = [
    "HandFrame",
    "HistoryCreate",
    "HistoryUpdate",
    "LandmarkFrame",
    "SampleCreate",
    "SampleResponse",
    "SentenceRequest",
    "SettingsUpdate",
    "SignCreate",
    "TrainingRequest",
]
