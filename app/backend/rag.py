"""Local RAG (NotebookLM-style): SQLite store + Ollama embeddings + hybrid retrieval.

Adapted (lean) from the gemma-notebook project: ingest PDFs/text -> chunk ->
embed with a local Ollama embedding model -> store in SQLite with FTS ->
hybrid (vector + keyword) retrieval -> return cited evidence chunks.
"""

from __future__ import annotations

import io
import json
import logging
import math
import os
import re
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

DATA_DIR = Path(os.getenv("RAG_DATA_DIR", Path(__file__).resolve().parent.parent.parent / "rag_data"))
DB_PATH = DATA_DIR / "rag.db"
FILES_DIR = DATA_DIR / "files"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "embeddinggemma:300m")
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "150"))
MIN_SIMILARITY = float(os.getenv("RAG_MIN_SIMILARITY", "0.20"))

_lock = threading.RLock()


def _uid() -> str:
    return uuid.uuid4().hex


@contextmanager
def connection():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FILES_DIR.mkdir(parents=True, exist_ok=True)
    with _lock:
        conn = sqlite3.connect(DB_PATH, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()


def init_db() -> None:
    with connection() as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
              id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL,
              char_count INTEGER NOT NULL DEFAULT 0, page_count INTEGER,
              created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS chunks (
              id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
              ordinal INTEGER NOT NULL, page INTEGER, section TEXT, text TEXT NOT NULL,
              embedding BLOB
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
              text, chunk_id UNINDEXED, tokenize='porter'
            );
            """
        )


# ---- extraction & chunking -------------------------------------------------

def extract_text(name: str, data: bytes) -> tuple[str, int]:
    """Extract plain text from a PDF or text file. Returns (text, page_count)."""
    low = name.lower()
    if low.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = []
        for page in reader.pages:
            try:
                pages.append(page.extract_text() or "")
            except Exception:
                pages.append("")
        return "\n\n".join(pages), len(reader.pages)
    # Treat everything else as UTF-8 text.
    try:
        return data.decode("utf-8", errors="ignore"), None
    except Exception:
        return data.decode("latin-1", errors="ignore"), None


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Dict[str, Any]]:
    """Split text into overlapping chunks on paragraph/sentence boundaries."""
    text = re.sub(r"\r\n?", "\n", text or "").strip()
    if not text:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: List[Dict[str, Any]] = []
    buf = ""
    for para in paragraphs:
        if len(buf) + len(para) + 2 <= size:
            buf = f"{buf}\n\n{para}" if buf else para
            continue
        if buf:
            chunks.append({"text": buf, "section": None})
        if len(para) <= size:
            buf = para
        else:
            # Hard-split very long paragraphs on sentence boundaries.
            sentences = re.split(r"(?<=[.!?])\s+", para)
            buf = ""
            for sent in sentences:
                if len(buf) + len(sent) + 1 <= size:
                    buf = f"{buf} {sent}".strip()
                else:
                    if buf:
                        chunks.append({"text": buf, "section": None})
                    buf = sent
    if buf:
        chunks.append({"text": buf, "section": None})
    # Add overlap between consecutive chunks for context continuity.
    if overlap > 0 and len(chunks) > 1:
        for i in range(1, len(chunks)):
            tail = chunks[i - 1]["text"][-overlap:]
            chunks[i]["text"] = (tail + " " + chunks[i]["text"]).strip()
    return chunks


# ---- embeddings ------------------------------------------------------------

def embed(texts: List[str]) -> List[List[float]]:
    """Embed texts with the local Ollama embedding model."""
    if not texts:
        return []
    out: List[List[float]] = []
    with httpx.Client(timeout=60) as client:
        for i in range(0, len(texts), 32):
            batch = texts[i : i + 32]
            resp = client.post(f"{OLLAMA_URL}/api/embed", json={"model": EMBED_MODEL, "input": batch})
            resp.raise_for_status()
            out.extend(resp.json()["embeddings"])
    return out


def _pack(vec: List[float]) -> bytes:
    import struct

    return struct.pack(f"<{len(vec)}f", *vec)


def _unpack(blob: bytes) -> List[float]:
    import struct

    return list(struct.unpack(f"<{len(blob) // 4}f", blob))


def _cosine(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# ---- ingestion -------------------------------------------------------------

def add_document(name: str, data: bytes) -> Dict[str, Any]:
    """Ingest a document: extract, chunk, embed, store."""
    init_db()
    text, page_count = extract_text(name, data)
    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("No extractable text found in the document.")
    vectors = embed([c["text"] for c in chunks])
    doc_id = _uid()
    kind = "pdf" if name.lower().endswith(".pdf") else "text"
    with connection() as db:
        db.execute(
            "INSERT INTO documents(id,name,kind,char_count,page_count) VALUES(?,?,?,?,?)",
            (doc_id, name, kind, len(text), page_count),
        )
        for i, (c, vec) in enumerate(zip(chunks, vectors)):
            cid = _uid()
            db.execute(
                "INSERT INTO chunks(id,document_id,ordinal,page,section,text,embedding) VALUES(?,?,?,?,?,?,?)",
                (cid, doc_id, i, None, c.get("section"), c["text"], _pack(vec)),
            )
            db.execute("INSERT INTO chunk_fts(text,chunk_id) VALUES(?,?)", (c["text"], cid))
    return {"id": doc_id, "name": name, "chunks": len(chunks), "chars": len(text), "pages": page_count}


def list_documents() -> List[Dict[str, Any]]:
    init_db()
    with connection() as db:
        rows = db.execute(
            "SELECT d.*, (SELECT COUNT(*) FROM chunks c WHERE c.document_id=d.id) AS chunks "
            "FROM documents d ORDER BY d.created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def delete_document(doc_id: str) -> None:
    with connection() as db:
        ids = [r["id"] for r in db.execute("SELECT id FROM chunks WHERE document_id=?", (doc_id,))]
        for cid in ids:
            db.execute("DELETE FROM chunk_fts WHERE chunk_id=?", (cid,))
        db.execute("DELETE FROM documents WHERE id=?", (doc_id,))


def has_documents() -> bool:
    init_db()
    with connection() as db:
        return db.execute("SELECT 1 FROM documents LIMIT 1").fetchone() is not None


# ---- retrieval -------------------------------------------------------------

def retrieve(query: str, k: int = 6) -> List[Dict[str, Any]]:
    """Hybrid retrieval: vector similarity + keyword (FTS) rescue."""
    init_db()
    query = (query or "").strip()
    if not query:
        return []
    with connection() as db:
        rows = db.execute(
            "SELECT c.id,c.text,c.page,c.section,c.embedding,d.name AS doc_name "
            "FROM chunks c JOIN documents d ON d.id=c.document_id"
        ).fetchall()
        # FTS keyword hits.
        fts_ids = set()
        try:
            tokens = re.findall(r"[\w]{3,}", query.lower())[:10]
            if tokens:
                fts = " OR ".join(f'"{t}"' for t in tokens)
                fts_ids = {
                    r["chunk_id"]
                    for r in db.execute("SELECT chunk_id FROM chunk_fts WHERE chunk_fts MATCH ? LIMIT 50", (fts,))
                }
        except Exception:
            pass
    if not rows:
        return []
    try:
        qvec = embed([query])[0]
    except Exception as exc:
        logger.warning("RAG query embedding failed: %s", exc)
        qvec = None
    scored = []
    for r in rows:
        sim = _cosine(qvec, _unpack(r["embedding"])) if qvec and r["embedding"] else 0.0
        rescue = r["id"] in fts_ids
        if sim < MIN_SIMILARITY and not rescue:
            continue
        score = sim + (0.15 if rescue else 0.0)
        scored.append({"id": r["id"], "text": r["text"], "page": r["page"],
                       "doc": r["doc_name"], "similarity": sim, "score": score})
    scored.sort(key=lambda x: -x["score"])
    return scored[:k]


def evidence_block(chunks: List[Dict[str, Any]]) -> str:
    """Serialize retrieved chunks as cited evidence for the prompt."""
    return "\n".join(
        json.dumps(
            {"citation": f"D{i}", "document": c["doc"], "text": c["text"]},
            ensure_ascii=False,
        )
        for i, c in enumerate(chunks, 1)
    )
