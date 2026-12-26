"""Sign library: starter vocabulary, custom signs and dataset/model status."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from ml.dataset import canonical_label, dataset_stats
from ml.sentence_generator import SIGN_VOCABULARY
from ml.inference import ModelService

from ..config import AppConfig
from ..database.db import Database


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def display_name(label: str) -> str:
    if label == "I":
        return "I"
    words = label.lower().split()
    return " ".join(word.capitalize() for word in words) if words else label


class SignService:
    def __init__(self, config: AppConfig, database: Database, model_service: ModelService) -> None:
        self.config = config
        self.database = database
        self.model_service = model_service

    # -------------------------------------------------------------- custom rows
    def _custom_rows(self) -> dict[str, dict[str, Any]]:
        with self.database.connection() as connection:
            rows = connection.execute("SELECT * FROM custom_signs ORDER BY name COLLATE NOCASE").fetchall()
        return {row["label"]: dict(row) for row in rows}

    def ensure_sign(self, label: str) -> None:
        """Register a label collected in training as a custom sign when unknown."""
        canonical = canonical_label(label)
        if canonical in SIGN_VOCABULARY:
            return
        with self.database.connection() as connection:
            existing = connection.execute("SELECT 1 FROM custom_signs WHERE label = ?", (canonical,)).fetchone()
            if existing is not None:
                return
            now = _now()
            connection.execute(
                """
                INSERT INTO custom_signs (label, name, meaning, category, reference_media, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    canonical,
                    display_name(canonical),
                    "User-defined sign collected on the Sign Training page. Add a clear meaning for this sign.",
                    "Custom",
                    None,
                    now,
                    now,
                ),
            )

    def add_custom_sign(
        self,
        *,
        name: str,
        meaning: str,
        category: str | None = None,
        reference_media: str | None = None,
    ) -> dict[str, Any]:
        canonical = canonical_label(name)
        if canonical in SIGN_VOCABULARY:
            raise ValueError(f"'{display_name(canonical)}' already exists in the sign library.")
        meaning = (meaning or "").strip()
        if len(meaning) < 2:
            raise ValueError("Please enter a short meaning for the sign.")
        if len(meaning) > 300:
            raise ValueError("Meaning must be at most 300 characters.")
        category = (category or "Custom").strip() or "Custom"
        if len(category) > 40:
            raise ValueError("Category must be at most 40 characters.")
        media = (reference_media or "").strip() or None
        if media is not None:
            if len(media) > 500:
                raise ValueError("Reference media link is too long.")
            if not re.match(r"^(https?://|/)", media):
                raise ValueError("Reference media must be an http(s) link or a local path starting with '/'.")
        with self.database.connection() as connection:
            existing = connection.execute("SELECT 1 FROM custom_signs WHERE label = ?", (canonical,)).fetchone()
            if existing is not None:
                raise ValueError(f"'{display_name(canonical)}' already exists in the sign library.")
            now = _now()
            connection.execute(
                """
                INSERT INTO custom_signs (label, name, meaning, category, reference_media, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (canonical, display_name(canonical), meaning, category, media, now, now),
            )
        return self._item(canonical, self._custom_rows().get(canonical), None, set(), {})

    # ------------------------------------------------------------------ library
    def _item(
        self,
        label: str,
        custom: dict[str, Any] | None,
        base: dict[str, str] | None,
        model_labels: set[str],
        counts: dict[str, int],
    ) -> dict[str, Any]:
        if base is not None:
            name = display_name(label)
            meaning = base["meaning"]
            category = base["category"]
            reference_media = None
            is_custom = False
        elif custom is not None:
            name = custom["name"]
            meaning = custom["meaning"]
            category = custom["category"]
            reference_media = custom.get("reference_media")
            is_custom = True
        else:
            name = display_name(label)
            meaning = "User-defined sign collected on the Sign Training page. No description has been added yet."
            category = "Custom"
            reference_media = None
            is_custom = True
        sample_count = int(counts.get(label, 0))
        trained = label in model_labels
        if trained:
            status = "ready"
        elif sample_count > 0:
            status = "needs_training"
        else:
            status = "no_data"
        return {
            "label": label,
            "name": name,
            "meaning": meaning,
            "category": category,
            "sample_count": sample_count,
            "trained": trained,
            "recognition_supported": trained,
            "status": status,
            "reference_media": reference_media,
            "is_custom": is_custom,
        }

    def list_signs(self, query: str = "") -> dict[str, Any]:
        stats = dataset_stats(self.config.dataset_dir)
        counts: dict[str, int] = stats["per_label"]
        model_status = self.model_service.status()
        model_labels = set(model_status.get("labels") or [])
        custom_rows = self._custom_rows()

        ordered_labels: list[str] = list(SIGN_VOCABULARY.keys())
        for label in sorted(custom_rows.keys()):
            if label not in ordered_labels:
                ordered_labels.append(label)
        for label in sorted(set(counts) | model_labels):
            if label not in ordered_labels:
                ordered_labels.append(label)

        items = [
            self._item(label, custom_rows.get(label), SIGN_VOCABULARY.get(label), model_labels, counts)
            for label in ordered_labels
        ]
        for item in items:
            item["sources"] = stats["sources"].get(item["label"], [])
        search = (query or "").strip().lower()
        if search:
            items = [
                item
                for item in items
                if search in item["name"].lower()
                or search in item["label"].lower()
                or search in item["meaning"].lower()
                or search in item["category"].lower()
                or search in " ".join(item["label"].split()).lower()
            ]
        return {
            "items": items,
            "total": len(items),
            "trained_count": sum(1 for item in items if item["trained"]),
            "vocabulary_count": len(ordered_labels),
            "model_labels": sorted(model_labels),
            "query": query or "",
        }


__all__ = ["SignService", "display_name"]
