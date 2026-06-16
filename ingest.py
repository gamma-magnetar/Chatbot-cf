"""Ingestion CLI.  Usage: python -m app.ingest /path/to/docs

Walks a directory, chunks each supported file structurally, embeds chunks locally,
and writes them to the SQLite store. Idempotent on file path, so re-running
re-syncs changed files.
"""
import sys
from pathlib import Path

from .ingestion.chunker import chunk_document
from .ingestion.embeddings import embed_documents
from .ingestion.loaders import SUPPORTED, load_file
from .store import connect, init_schema, insert_chunk, upsert_document


def _embedding_input(title: str, heading_path: str, content: str) -> str:
    prefix = title if not heading_path else f"{title} — {heading_path}"
    return f"{prefix}\n\n{content}"


def ingest_path(root: str) -> None:
    files = [p for p in Path(root).rglob("*") if p.suffix.lower() in SUPPORTED]
    if not files:
        print(f"No supported files found under {root}")
        return

    print(f"Found {len(files)} file(s). Ingesting (first run downloads the model)...")
    conn = connect()
    try:
        for path in files:
            try:
                title, text = load_file(path)
            except Exception as e:  # noqa: BLE001
                print(f"  skip {path.name}: {e}")
                continue

            chunks = chunk_document(text)
            if not chunks:
                print(f"  skip {path.name}: no content")
                continue

            vectors = embed_documents(
                [_embedding_input(title, c.heading_path, c.content) for c in chunks]
            )
            doc_id = upsert_document(conn, "filesystem", str(path.resolve()), title)
            for c, vec in zip(chunks, vectors):
                insert_chunk(conn, doc_id, c.ord, c.heading_path, c.content, vec)
            conn.commit()
            print(f"  ok  {path.name}: {len(chunks)} chunk(s)")
    finally:
        conn.close()
    print("Done.")


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m app.ingest /path/to/docs")
        sys.exit(1)
    init_schema()
    ingest_path(sys.argv[1])


if __name__ == "__main__":
    main()
