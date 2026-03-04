"""SQLite-vec implementation of VectorDB."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import struct
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

import sqlite_vec

from adapters.db import VectorDB


def _serialize_f32(vector: list[float]) -> bytes:
    """Pack a list of floats into a compact little-endian float32 blob."""
    return struct.pack(f"<{len(vector)}f", *vector)


class SQLiteVecDB(VectorDB):
    """Personal-scale vector DB backed by SQLite + sqlite-vec."""

    def __init__(self, db_path: str = "./mesh.db") -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None

    # ------------------------------------------------------------------
    # Connection helpers
    # ------------------------------------------------------------------

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(
                self._db_path, check_same_thread=False
            )
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.enable_load_extension(True)
            sqlite_vec.load(self._conn)
            self._conn.enable_load_extension(False)
        return self._conn

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        conn = self._get_conn()
        with self._lock:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id          TEXT PRIMARY KEY,
                    content     TEXT NOT NULL,
                    embedding   BLOB NOT NULL,
                    source      TEXT NOT NULL,
                    source_id   TEXT NOT NULL,
                    visibility  TEXT NOT NULL CHECK(visibility IN ('public','private')),
                    metadata    TEXT NOT NULL DEFAULT '{}',
                    updated_at  TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS db_meta (
                    embedding_dim INTEGER NOT NULL
                );
                """
            )
            conn.commit()

    def _ensure_vec_table(self, dim: int) -> None:
        """Create the virtual vec0 table if it doesn't exist."""
        conn = self._get_conn()
        with self._lock:
            conn.execute(
                f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
                    id TEXT PRIMARY KEY,
                    embedding float[{dim}] distance_metric=cosine
                );
                """
            )
            conn.commit()

    def upsert_chunks(self, chunks: list[dict[str, Any]]) -> dict[str, int]:
        conn = self._get_conn()
        added = updated = skipped = 0

        # Load existing hashes for comparison
        if chunks:
            source = chunks[0].get("source", "")
            existing = self.get_chunk_hashes(source)
        else:
            existing = {}

        with self._lock:
            for chunk in chunks:
                sid = chunk["source_id"]
                meta = chunk.get("metadata", {})
                new_hash = meta.get("content_hash", "")

                if sid in existing:
                    if existing[sid] == new_hash:
                        skipped += 1
                        continue
                    # Update
                    conn.execute(
                        """
                        UPDATE chunks
                        SET content = ?, embedding = ?, metadata = ?,
                            updated_at = ?, visibility = ?
                        WHERE source = ? AND source_id = ?
                        """,
                        (
                            chunk["content"],
                            _serialize_f32(chunk["embedding"]),
                            json.dumps(meta),
                            chunk["updated_at"],
                            chunk["visibility"],
                            chunk["source"],
                            sid,
                        ),
                    )
                    # Update vec table
                    # Delete old vec entry first, then re-insert
                    row = conn.execute(
                        "SELECT id FROM chunks WHERE source = ? AND source_id = ?",
                        (chunk["source"], sid),
                    ).fetchone()
                    if row:
                        conn.execute(
                            "DELETE FROM vec_chunks WHERE id = ?",
                            (row["id"],),
                        )
                        conn.execute(
                            "INSERT INTO vec_chunks (id, embedding) VALUES (?, ?)",
                            (row["id"], _serialize_f32(chunk["embedding"])),
                        )
                    updated += 1
                else:
                    # Insert
                    chunk_id = chunk.get("id", str(uuid.uuid4()))
                    conn.execute(
                        """
                        INSERT INTO chunks (id, content, embedding, source,
                                            source_id, visibility, metadata, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chunk_id,
                            chunk["content"],
                            _serialize_f32(chunk["embedding"]),
                            chunk["source"],
                            sid,
                            chunk["visibility"],
                            json.dumps(meta),
                            chunk["updated_at"],
                        ),
                    )
                    conn.execute(
                        "INSERT INTO vec_chunks (id, embedding) VALUES (?, ?)",
                        (chunk_id, _serialize_f32(chunk["embedding"])),
                    )
                    added += 1
            conn.commit()

        return {"added": added, "updated": updated, "skipped": skipped}

    def search(
        self,
        embedding: list[float],
        top_k: int = 10,
        visibility: Literal["public", "all"] = "public",
    ) -> list[dict[str, Any]]:
        conn = self._get_conn()

        # Retrieve nearest from vec table
        rows = conn.execute(
            """
            SELECT id, distance
            FROM vec_chunks
            WHERE embedding MATCH ?
            ORDER BY distance
            LIMIT ?
            """,
            (_serialize_f32(embedding), top_k * 3),  # over-fetch to filter
        ).fetchall()

        if not rows:
            return []

        ids = [r["id"] for r in rows]
        distances = {r["id"]: r["distance"] for r in rows}

        placeholders = ",".join("?" for _ in ids)
        vis_clause = (
            "AND visibility = 'public'" if visibility == "public" else ""
        )
        chunk_rows = conn.execute(
            f"""
            SELECT id, content, source, source_id, visibility,
                   metadata, updated_at
            FROM chunks
            WHERE id IN ({placeholders}) {vis_clause}
            """,
            ids,
        ).fetchall()

        results = []
        for row in chunk_rows:
            results.append(
                {
                    "id": row["id"],
                    "content": row["content"],
                    "source": row["source"],
                    "source_id": row["source_id"],
                    "visibility": row["visibility"],
                    "metadata": json.loads(row["metadata"]),
                    "updated_at": row["updated_at"],
                    "score": 1.0 - distances.get(row["id"], 1.0),
                }
            )

        # Sort by score descending, return top_k
        results.sort(key=lambda r: r["score"], reverse=True)
        return results[:top_k]

    def get_stored_embedding_dim(self) -> int | None:
        conn = self._get_conn()
        row = conn.execute("SELECT embedding_dim FROM db_meta").fetchone()
        return row["embedding_dim"] if row else None

    def set_embedding_dim(self, dim: int) -> None:
        conn = self._get_conn()
        with self._lock:
            conn.execute("INSERT INTO db_meta (embedding_dim) VALUES (?)", (dim,))
            conn.commit()
        self._ensure_vec_table(dim)

    def get_chunk_hashes(self, source: str) -> dict[str, str]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT source_id, metadata FROM chunks WHERE source = ?",
            (source,),
        ).fetchall()
        result: dict[str, str] = {}
        for row in rows:
            meta = json.loads(row["metadata"])
            result[row["source_id"]] = meta.get("content_hash", "")
        return result

    def delete_by_source_id(self, source: str, source_id: str) -> int:
        conn = self._get_conn()
        with self._lock:
            ids = conn.execute(
                "SELECT id FROM chunks WHERE source = ? AND source_id = ?",
                (source, source_id),
            ).fetchall()
            if not ids:
                return 0
            chunk_ids = [r["id"] for r in ids]
            placeholders = ",".join("?" for _ in chunk_ids)
            conn.execute(
                f"DELETE FROM vec_chunks WHERE id IN ({placeholders})",
                chunk_ids,
            )
            conn.execute(
                "DELETE FROM chunks WHERE source = ? AND source_id = ?",
                (source, source_id),
            )
            conn.commit()
        return len(chunk_ids)

    def delete_by_source(self, source: str) -> int:
        conn = self._get_conn()
        with self._lock:
            ids = conn.execute(
                "SELECT id FROM chunks WHERE source = ?",
                (source,),
            ).fetchall()
            if not ids:
                return 0
            chunk_ids = [r["id"] for r in ids]
            placeholders = ",".join("?" for _ in chunk_ids)
            conn.execute(
                f"DELETE FROM vec_chunks WHERE id IN ({placeholders})",
                chunk_ids,
            )
            conn.execute(
                "DELETE FROM chunks WHERE source = ?",
                (source,),
            )
            conn.commit()
        return len(chunk_ids)

    def get_chunk_ids_for_source(self, source: str) -> dict[str, set[str]]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT id, source_id FROM chunks WHERE source = ?",
            (source,),
        ).fetchall()
        result: dict[str, set[str]] = {}
        for row in rows:
            result.setdefault(row["source_id"], set()).add(row["id"])
        return result
