# image_tool/src/feature_store.py

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from image_models import ImageMetadata, ImageRecord, _deserialize_array, _deserialize_keypoints

_SCHEMA_VERSION = 1


class FeatureStore:
    """SQLite-backed persistent store for :class:`ImageRecord` objects.

    Args:
        db_path: Path to the SQLite database file. Pass ``":memory:"`` for a
            temporary in-memory store.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = Path(db_path).expanduser()
        self._connect()
        self._ensure_schema()

    def _connect(self) -> None:
        self._conn = sqlite3.connect(str(self._db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")

    def _ensure_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS records (
                normalized_path    TEXT PRIMARY KEY,
                relative_path      TEXT NOT NULL,
                metadata_json      TEXT NOT NULL,
                phash              TEXT,
                keypoints_json     TEXT,
                descriptors_blob   BLOB,
                embedding_blob     BLOB,
                status             TEXT NOT NULL DEFAULT 'ready',
                error              TEXT
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_info (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        row = self._conn.execute(
            "SELECT value FROM schema_info WHERE key = 'schema_version'"
        ).fetchone()
        if row is None:
            self._conn.execute(
                "INSERT INTO schema_info (key, value) VALUES ('schema_version', ?)",
                (str(_SCHEMA_VERSION),),
            )
            self._conn.commit()

    @contextmanager
    def _transaction(self):
        try:
            yield
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def add_record(self, record: ImageRecord) -> None:
        """Insert or replace a record identified by its normalized absolute path."""
        normalized = str(record.path.expanduser().resolve())
        data = record.to_dict()
        metadata_json = json.dumps(data["metadata"])
        keypoints_json = json.dumps(data["keypoints"]) if data["keypoints"] is not None else None
        descriptors_blob = (
            json.dumps(data["descriptors"]).encode("utf-8")
            if data["descriptors"] is not None
            else None
        )
        embedding_blob = (
            json.dumps(data["embedding"]).encode("utf-8")
            if data["embedding"] is not None
            else None
        )

        with self._transaction():
            self._conn.execute(
                """
                INSERT INTO records
                    (normalized_path, relative_path, metadata_json, phash,
                     keypoints_json, descriptors_blob, embedding_blob, status, error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(normalized_path) DO UPDATE SET
                    relative_path      = excluded.relative_path,
                    metadata_json      = excluded.metadata_json,
                    phash              = excluded.phash,
                    keypoints_json     = excluded.keypoints_json,
                    descriptors_blob   = excluded.descriptors_blob,
                    embedding_blob     = excluded.embedding_blob,
                    status             = excluded.status,
                    error              = excluded.error
                """,
                (
                    normalized,
                    str(record.metadata.relative_path),
                    metadata_json,
                    data["phash"],
                    keypoints_json,
                    descriptors_blob,
                    embedding_blob,
                    data["status"],
                    data["error"],
                ),
            )

    def get_by_path(self, path: str | Path) -> ImageRecord | None:
        normalized = str(Path(path).expanduser().resolve())
        row = self._conn.execute(
            "SELECT * FROM records WHERE normalized_path = ?", (normalized,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def remove_by_path(self, path: str | Path) -> bool:
        normalized = str(Path(path).expanduser().resolve())
        cursor = self._conn.execute(
            "DELETE FROM records WHERE normalized_path = ?", (normalized,)
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def records(self) -> list[ImageRecord]:
        rows = self._conn.execute(
            "SELECT * FROM records ORDER BY normalized_path COLLATE NOCASE"
        ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def __len__(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM records").fetchone()
        return row[0]

    def file_signatures(self) -> dict[str, tuple[int, float]]:
        rows = self._conn.execute(
            "SELECT normalized_path, metadata_json FROM records"
        ).fetchall()
        signatures: dict[str, tuple[int, float]] = {}
        for row in rows:
            metadata = ImageMetadata.from_dict(json.loads(row["metadata_json"]))
            signatures[str(metadata.path)] = (
                metadata.size_bytes,
                metadata.modified_at,
            )
        return signatures

    def _row_to_record(self, row: sqlite3.Row) -> ImageRecord:
        metadata = ImageMetadata.from_dict(json.loads(row["metadata_json"]))
        keypoints = _deserialize_keypoints(json.loads(row["keypoints_json"]) if row["keypoints_json"] else None)
        descriptors = _deserialize_blob(row["descriptors_blob"])
        embedding = _deserialize_blob(row["embedding_blob"])
        return ImageRecord(
            metadata=metadata,
            phash=row["phash"],
            keypoints=keypoints,
            descriptors=descriptors,
            embedding=embedding,
            status=row["status"] or "ready",
            error=row["error"],
        )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "FeatureStore":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def _deserialize_blob(raw: bytes | None) -> Any:
    if raw is None:
        return None
    try:
        return _deserialize_array(json.loads(raw.decode("utf-8")))
    except (json.JSONDecodeError, KeyError, ValueError, TypeError):
        return None
