"""Persistent application settings stored as JSON values in SQLite."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from ..database.db import Database

DEFAULT_SETTINGS: dict[str, Any] = {
    "voice": "",
    "speech_rate": 1.0,
    "volume": 1.0,
    "auto_speak": False,
    "confidence_threshold": 0.70,
    "camera_device_id": "",
    "show_hands": True,
    "show_pose": True,
    "show_face": False,
    "language": "en",
    "theme": "dark",
    "save_history": True,
    "sentence_pause_seconds": 2.0,
    "min_stable_seconds": 0.45,
    "release_seconds": 0.45,
    "smoothing_window": 5,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SettingsService:
    def __init__(self, database: Database) -> None:
        self.database = database

    def get(self) -> dict[str, Any]:
        settings = dict(DEFAULT_SETTINGS)
        with self.database.connection() as connection:
            rows = connection.execute("SELECT key, value FROM settings").fetchall()
        for row in rows:
            key = row["key"]
            if key not in settings:
                continue
            try:
                settings[key] = json.loads(row["value"])
            except (TypeError, json.JSONDecodeError):
                continue
        return settings

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        allowed = {key: value for key, value in patch.items() if key in DEFAULT_SETTINGS and value is not None}
        if allowed:
            now = _now()
            with self.database.connection() as connection:
                for key, value in allowed.items():
                    connection.execute(
                        """
                        INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?)
                        ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                        """,
                        (key, json.dumps(value, ensure_ascii=False), now),
                    )
        return self.get()


__all__ = ["DEFAULT_SETTINGS", "SettingsService"]
