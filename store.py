"""Storage: a single SQLite file. No server, no Docker.

Three things live here:
  - documents / chunks tables (text + metadata)
  - an FTS5 virtual table for lexical (keyword/BM25) search
  - chunk embeddings stored as float32 blobs, loaded into a NumPy matrix at query
    time for cosine similarity (dot product on normalized vectors)

The `acl` column is kept (defaulting to 'public') so per-department permissions
can be added later without reshaping the store — same design as the API version.
"""
import sqlite3
from pathlib import Path

import numpy as np

from .config import DB_PATH, EMBED_DIM

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    source      TEXT NOT NULL,
    uri         TEXT NOT NULL UNIQUE,
    title       TEXT NOT NULL,
    acl         TEXT NOT NULL DEFAULT 'public',
    updated_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS chunks (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id  INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ord          INTEGER NOT NULL,
    heading_path TEXT,
    content      TEXT NOT NULL,
    acl          TEXT NOT NULL DEFAULT 'public',
    embedding    BLOB NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    content,
    heading_path,
    content='chunks',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, content, heading_path)
    VALUES (new.id, new.content, new.heading_path);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content, heading_path)
    VALUES ('delete', old.id, old.content, old.heading_path);
END;
"""


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_schema() -> None:
    conn = connect()
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()


def upsert_document(conn: sqlite3.Connection, source: str, uri: str, title: str,
                    acl: str = "public") -> int:
    cur = conn.execute(
        """
        INSERT INTO documents (source, uri, title, acl, updated_at)
        VALUES (?, ?, ?, ?, datetime('now'))
        ON CONFLICT(uri) DO UPDATE SET title=excluded.title, updated_at=datetime('now')
        RETURNING id
        """,
        (source, uri, title, acl),
    )
    doc_id = cur.fetchone()[0]
    conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
    return doc_id


def insert_chunk(conn: sqlite3.Connection, document_id: int, ord_: int,
                 heading_path: str, content: str, embedding: np.ndarray,
                 acl: str = "public") -> None:
    conn.execute(
        """
        INSERT INTO chunks (document_id, ord, heading_path, content, acl, embedding)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (document_id, ord_, heading_path, content, acl,
         embedding.astype(np.float32).tobytes()),
    )


def load_vector_index(conn: sqlite3.Connection, user_acls: list[str]):
    """Load all authorized chunk embeddings into one (n, dim) matrix.

    Returns (ids, matrix). For a corpus up to a few hundred thousand chunks this
    in-memory approach is simple and fast; swap in FAISS/hnswlib if you outgrow it.
    """
    placeholders = ",".join("?" for _ in user_acls)
    rows = conn.execute(
        f"SELECT id, embedding FROM chunks WHERE acl IN ({placeholders})",
        user_acls,
    ).fetchall()
    if not rows:
        return [], np.zeros((0, EMBED_DIM), dtype=np.float32)
    ids = [r[0] for r in rows]
    mat = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float32)
    mat = mat.reshape(len(ids), EMBED_DIM)
    return ids, mat


def fetch_chunks(conn: sqlite3.Connection, ids: list[int]) -> dict[int, dict]:
    if not ids:
        return {}
    placeholders = ",".join("?" for _ in ids)
    rows = conn.execute(
        f"""
        SELECT c.id, c.content, c.heading_path, d.title, d.uri, d.source
        FROM chunks c JOIN documents d ON d.id = c.document_id
        WHERE c.id IN ({placeholders})
        """,
        ids,
    ).fetchall()
    return {
        r[0]: {"id": r[0], "content": r[1], "heading_path": r[2],
               "title": r[3], "uri": r[4], "source": r[5]}
        for r in rows
    }


def keyword_search(conn: sqlite3.Connection, query: str, user_acls: list[str],
                   limit: int) -> list[int]:
    """Return chunk ids ranked by FTS5 BM25 (best first), ACL-scoped."""
    fts_query = " OR ".join(
        w for w in ("".join(c if c.isalnum() else " " for c in query)).split() if w
    )
    if not fts_query:
        return []
    placeholders = ",".join("?" for _ in user_acls)
    rows = conn.execute(
        f"""
        SELECT c.id
        FROM chunks_fts f
        JOIN chunks c ON c.id = f.rowid
        WHERE chunks_fts MATCH ? AND c.acl IN ({placeholders})
        ORDER BY bm25(chunks_fts)
        LIMIT ?
        """,
        (fts_query, *user_acls, limit),
    ).fetchall()
    return [r[0] for r in rows]
