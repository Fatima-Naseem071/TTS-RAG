"""Chroma (vector store) and SQLite (tables) indexing."""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import chromadb

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_PATH = BASE_DIR / "data" / "chroma_db"
SQLITE_PATH = BASE_DIR / "data" / "papers.db"
COLLECTION_NAME = "tts_papers"


# ---------------------------------------------------------------------------
# ChromaDB helpers
# ---------------------------------------------------------------------------

def get_chroma_client() -> chromadb.PersistentClient:
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_PATH))


def get_collection(client: chromadb.PersistentClient | None = None):
    if client is None:
        client = get_chroma_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def index_chunks(chunks: list[dict], embeddings: list[list[float]]) -> None:
    """Upsert text chunks with embeddings into ChromaDB."""
    if not chunks:
        return

    collection = get_collection()
    ids, documents, metadatas, embs = [], [], [], []

    for chunk, emb in zip(chunks, embeddings):
        ids.append(chunk["chunk_id"])
        documents.append(chunk["text"])
        metadatas.append(
            {
                "paper_title": chunk.get("paper_title", ""),
                "section": chunk.get("section", ""),
                "year": chunk.get("year", ""),
                "authors": chunk.get("authors", ""),
                "chunk_index": str(chunk.get("chunk_index", 0)),
                "language": chunk.get("language", "en"),
            }
        )
        embs.append(emb)

    batch = 100
    for i in range(0, len(ids), batch):
        collection.upsert(
            ids=ids[i : i + batch],
            documents=documents[i : i + batch],
            metadatas=metadatas[i : i + batch],
            embeddings=embs[i : i + batch],
        )

    print(f"  Indexed {len(ids)} chunks in ChromaDB.")


def get_chroma_count() -> int:
    try:
        return get_collection().count()
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# SQLite helpers
# ---------------------------------------------------------------------------

def get_sqlite_conn() -> sqlite3.Connection:
    SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(SQLITE_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_registry(cursor: sqlite3.Cursor) -> None:
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS table_registry (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            table_name  TEXT UNIQUE,
            paper_title TEXT,
            year        TEXT,
            page_number INTEGER,
            columns_json TEXT
        )
        """
    )


def store_tables(tables: list[dict]) -> None:
    """Store extracted tables in SQLite with a dynamic schema."""
    if not tables:
        return

    conn = get_sqlite_conn()
    cursor = conn.cursor()
    _ensure_registry(cursor)

    stored = 0
    for idx, tdata in enumerate(tables):
        columns: list[str] = tdata["columns"]
        rows: list[dict] = tdata["rows"]
        if not rows:
            continue

        paper_title: str = tdata["paper_title"]
        page_num: int = tdata["page_number"]

        safe = re.sub(r"[^\w]", "_", paper_title.lower())[:25]
        table_name = f"t_{safe}_{page_num}_{idx}"

        # Create dynamic table
        col_defs = ", ".join(f'"{c}" TEXT' for c in columns)
        cursor.execute(f'CREATE TABLE IF NOT EXISTS "{table_name}" ({col_defs})')

        for row in rows:
            cols_str = ", ".join(f'"{k}"' for k in row)
            placeholders = ", ".join("?" for _ in row)
            try:
                cursor.execute(
                    f'INSERT INTO "{table_name}" ({cols_str}) VALUES ({placeholders})',
                    list(row.values()),
                )
            except Exception as exc:
                print(f"  [WARNING] Row insert: {exc}")

        # Register metadata (ignore if already exists)
        try:
            cursor.execute(
                """
                INSERT OR IGNORE INTO table_registry
                    (table_name, paper_title, year, page_number, columns_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (table_name, paper_title, tdata.get("year", ""), page_num, json.dumps(columns)),
            )
        except Exception:
            pass

        stored += 1

    conn.commit()
    conn.close()
    print(f"  Stored {stored} tables in SQLite.")


def get_sqlite_table_count() -> int:
    try:
        conn = get_sqlite_conn()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM table_registry")
        count = cursor.fetchone()[0]
        conn.close()
        return count
    except Exception:
        return 0
