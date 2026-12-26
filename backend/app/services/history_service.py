"""Conversation history persistence, statistics and CSV export."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from typing import Any

from ..database.db import Database
from ..utils.exceptions import NotFoundError


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _row_to_record(row: Any) -> dict[str, Any]:
    try:
        tokens = json.loads(row["tokens_json"])
        if not isinstance(tokens, list):
            tokens = []
    except (TypeError, json.JSONDecodeError):
        tokens = []
    return {
        "id": int(row["id"]),
        "model_version": row["model_version"],
        "timestamp": row["timestamp"],
        "tokens": tokens,
        "generated_sentence": row["generated_sentence"],
        "final_sentence": row["final_sentence"],
        "confidence": float(row["confidence"]),
        "language": row["language"],
    }


class HistoryService:
    def __init__(self, database: Database) -> None:
        self.database = database

    def add(
        self,
        *,
        tokens: list[str],
        generated_sentence: str,
        final_sentence: str,
        confidence: float,
        language: str,
        model_version: str | None = None,
    ) -> dict[str, Any]:
        final_sentence = (final_sentence or "").strip()
        if not final_sentence:
            raise ValueError("Final sentence cannot be empty.")
        timestamp = _now()
        with self.database.connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO history (timestamp, tokens_json, generated_sentence, final_sentence, confidence, language, model_version)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    json.dumps([str(token) for token in tokens], ensure_ascii=False),
                    generated_sentence or "",
                    final_sentence,
                    float(confidence),
                    language, model_version,
                ),
            )
            record_id = int(cursor.lastrowid)
        record = self.get(record_id)
        if record is None:
            raise RuntimeError("History record could not be read after saving.")
        return record

    def get(self, record_id: int) -> dict[str, Any] | None:
        with self.database.connection() as connection:
            row = connection.execute("SELECT * FROM history WHERE id = ?", (int(record_id),)).fetchone()
        return _row_to_record(row) if row is not None else None

    def list(self, *, query: str = "", limit: int = 50, offset: int = 0) -> dict[str, Any]:
        limit = min(max(int(limit), 1), 200)
        offset = max(int(offset), 0)
        search = (query or "").strip()
        where = ""
        params: list[Any] = []
        if search:
            pattern = f"%{search}%"
            where = (
                "WHERE final_sentence LIKE ? OR generated_sentence LIKE ? "
                "OR tokens_json LIKE ? OR CAST(timestamp AS TEXT) LIKE ?"
            )
            params = [pattern, pattern, pattern, pattern]
        with self.database.connection() as connection:
            total = int(
                connection.execute(f"SELECT COUNT(*) AS count FROM history {where}", params).fetchone()["count"]
            )
            rows = connection.execute(
                f"SELECT * FROM history {where} ORDER BY timestamp DESC, id DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
        return {"items": [_row_to_record(row) for row in rows], "total": total, "limit": limit, "offset": offset}

    def update(
        self,
        record_id: int,
        *,
        final_sentence: str | None = None,
        language: str | None = None,
    ) -> dict[str, Any]:
        updates: list[str] = []
        params: list[Any] = []
        if final_sentence is not None:
            cleaned = final_sentence.strip()
            if not cleaned:
                raise ValueError("Final sentence cannot be empty.")
            updates.append("final_sentence = ?")
            params.append(cleaned)
        if language is not None:
            updates.append("language = ?")
            params.append(language)
        if not updates:
            record = self.get(record_id)
            if record is None:
                raise NotFoundError(f"History record {record_id} was not found.")
            return record
        with self.database.connection() as connection:
            cursor = connection.execute(
                f"UPDATE history SET {', '.join(updates)} WHERE id = ?", [*params, int(record_id)]
            )
            if cursor.rowcount == 0:
                raise NotFoundError(f"History record {record_id} was not found.")
        record = self.get(record_id)
        if record is None:
            raise NotFoundError(f"History record {record_id} was not found.")
        return record

    def delete(self, record_id: int) -> bool:
        with self.database.connection() as connection:
            cursor = connection.execute("DELETE FROM history WHERE id = ?", (int(record_id),))
            deleted = cursor.rowcount > 0
        if not deleted:
            raise NotFoundError(f"History record {record_id} was not found.")
        return True

    def clear(self) -> int:
        with self.database.connection() as connection:
            cursor = connection.execute("DELETE FROM history")
            return int(cursor.rowcount)

    def stats(self) -> dict[str, Any]:
        with self.database.connection() as connection:
            totals = connection.execute(
                """
                SELECT COUNT(*) AS total, COALESCE(AVG(confidence), 0) AS avg_confidence,
                       SUM(CASE WHEN date(timestamp) = date('now') THEN 1 ELSE 0 END) AS today
                FROM history
                """
            ).fetchone()
            rows = connection.execute("SELECT tokens_json FROM history").fetchall()
        token_counts: dict[str, int] = {}
        for row in rows:
            try:
                tokens = json.loads(row["tokens_json"])
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(tokens, list):
                continue
            for token in tokens:
                key = str(token)
                token_counts[key] = token_counts.get(key, 0) + 1
        top_signs = sorted(token_counts.items(), key=lambda item: (-item[1], item[0]))[:5]
        return {
            "total_translations": int(totals["total"] or 0),
            "average_confidence": round(float(totals["avg_confidence"] or 0.0), 4),
            "today_translations": int(totals["today"] or 0),
            "top_signs": [{"label": label, "count": count} for label, count in top_signs],
        }

    def export_csv(self) -> str:
        # Export every record, not just one page.
        with self.database.connection() as connection:
            rows = connection.execute("SELECT * FROM history ORDER BY timestamp DESC, id DESC").fetchall()
        records = [_row_to_record(row) for row in rows]
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(
            ["id", "timestamp", "tokens", "generated_sentence", "final_sentence", "confidence", "language"]
        )
        for record in records:
            writer.writerow(
                [
                    record["id"],
                    record["timestamp"],
                    " | ".join(record["tokens"]),
                    record["generated_sentence"],
                    record["final_sentence"],
                    f"{record['confidence']:.4f}",
                    record["language"],
                ]
            )
        return "\ufeff" + buffer.getvalue()


__all__ = ["HistoryService"]
