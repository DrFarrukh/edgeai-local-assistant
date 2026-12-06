"""Local RAG (NotebookLM-style): SQLite store + Ollama embeddings + hybrid retrieval.

Adapted (lean) from the gemma-notebook project: ingest PDFs/text -> chunk ->
embed with a local Ollama embedding model -> store in SQLite with FTS ->
hybrid (vector + keyword) retrieval -> return cited evidence chunks.
"""

from __future__ import annotations

import hashlib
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
MAX_LIBRARY_BYTES = 100 * 1024 * 1024  # 100 MB total library quota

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
              sha256 TEXT,
              size_bytes INTEGER NOT NULL DEFAULT 0,
              created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS chat_documents (
              chat_id TEXT NOT NULL,
              document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
              attached_at REAL NOT NULL DEFAULT (unixepoch()),
              PRIMARY KEY (chat_id, document_id)
            );
            CREATE INDEX IF NOT EXISTS idx_chat_docs_chat ON chat_documents(chat_id);
            CREATE TABLE IF NOT EXISTS chunks (
              id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
              ordinal INTEGER NOT NULL, page INTEGER, section TEXT, text TEXT NOT NULL,
              embedding BLOB
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
              text, chunk_id UNINDEXED, tokenize='porter'
            );
            CREATE TABLE IF NOT EXISTS image_cache (
              sha256 TEXT PRIMARY KEY,
              description TEXT NOT NULL,
              vision_model TEXT,
              created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            """
        )
        # Migrate existing DBs that don't yet have sha256 or size_bytes on documents.
        cols = {r["name"] for r in db.execute("PRAGMA table_info(documents)")}
        if "sha256" not in cols:
            db.execute("ALTER TABLE documents ADD COLUMN sha256 TEXT")
        if "size_bytes" not in cols:
            db.execute("ALTER TABLE documents ADD COLUMN size_bytes INTEGER NOT NULL DEFAULT 0")
        db.execute("UPDATE documents SET size_bytes = char_count WHERE size_bytes = 0 AND char_count > 0")
        db.execute("CREATE INDEX IF NOT EXISTS idx_documents_sha256 ON documents(sha256)")


def total_library_bytes() -> int:
    """Return total stored size in bytes across all documents in the library."""
    init_db()
    with connection() as db:
        row = db.execute("SELECT COALESCE(SUM(size_bytes), 0) AS total FROM documents").fetchone()
        return int(row["total"]) if row else 0


def get_image_cache(sha256: str) -> Optional[str]:
    """Return cached vision description for an image sha256, if present."""
    init_db()
    with connection() as db:
        row = db.execute("SELECT description FROM image_cache WHERE sha256=?", (sha256,)).fetchone()
        return str(row["description"]) if row else None


def set_image_cache(sha256: str, description: str, vision_model: Optional[str] = None) -> None:
    """Persist a vision description for an image sha256."""
    init_db()
    with connection() as db:
        db.execute(
            "INSERT OR REPLACE INTO image_cache(sha256, description, vision_model) VALUES(?, ?, ?)",
            (sha256, description, vision_model),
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
    if low.endswith(".docx"):
        import zipfile
        import xml.etree.ElementTree as ET

        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        paras = []
        for p in root.findall(".//w:p", ns):
            runs = [t.text for t in p.findall(".//w:t", ns) if t.text]
            if runs:
                paras.append("".join(runs))
        return "\n\n".join(paras), None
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

def find_by_hash(sha: str, chat_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Return existing document metadata if sha256 is already in the library (and attach to chat_id)."""
    init_db()
    with connection() as db:
        existing = db.execute(
            "SELECT d.id, d.name, d.kind, d.char_count, d.page_count, d.size_bytes, "
            "(SELECT COUNT(*) FROM chunks c WHERE c.document_id=d.id) AS chunks "
            "FROM documents d WHERE d.sha256=? LIMIT 1",
            (sha,),
        ).fetchone()
        if not existing:
            return None
        doc_id = existing["id"]
        if chat_id:
            db.execute(
                "INSERT OR IGNORE INTO chat_documents(chat_id, document_id) VALUES(?, ?)",
                (chat_id, doc_id),
            )
        return {
            "id": doc_id,
            "name": existing["name"],
            "kind": existing["kind"],
            "chunks": existing["chunks"],
            "chars": existing["char_count"],
            "pages": existing["page_count"],
            "size_bytes": existing["size_bytes"],
            "deduplicated": True,
        }


def add_text_document(
    name: str,
    text: str,
    kind: str = "text",
    sha: Optional[str] = None,
    page_count: Optional[int] = None,
    chat_id: Optional[str] = None,
    size_bytes: int = 0,
) -> Dict[str, Any]:
    """Ingest pre-extracted text (e.g. from image OCR/caption or audio transcript)."""
    init_db()
    sha = sha or hashlib.sha256(text.encode("utf-8")).hexdigest()
    existing = find_by_hash(sha, chat_id=chat_id)
    if existing:
        return existing
    actual_size = size_bytes if size_bytes > 0 else len(text.encode("utf-8"))
    if total_library_bytes() + actual_size > MAX_LIBRARY_BYTES:
        raise ValueError("Library quota (100 MB) exceeded. Delete unused files from your library first.")
    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("No extractable text found in the file.")
    vectors = embed([c["text"] for c in chunks])
    doc_id = _uid()
    with connection() as db:
        row = db.execute("SELECT COALESCE(SUM(size_bytes), 0) AS total FROM documents").fetchone()
        current_total = int(row["total"]) if row else 0
        if current_total + actual_size > MAX_LIBRARY_BYTES:
            raise ValueError("Library quota (100 MB) exceeded. Delete unused files from your library first.")
        db.execute(
            "INSERT INTO documents(id,name,kind,char_count,page_count,sha256,size_bytes) VALUES(?,?,?,?,?,?,?)",
            (doc_id, name, kind, len(text), page_count, sha, actual_size),
        )
        for i, (c, vec) in enumerate(zip(chunks, vectors)):
            cid = _uid()
            db.execute(
                "INSERT INTO chunks(id,document_id,ordinal,page,section,text,embedding) VALUES(?,?,?,?,?,?,?)",
                (cid, doc_id, i, None, c.get("section"), c["text"], _pack(vec)),
            )
            db.execute("INSERT INTO chunk_fts(text,chunk_id) VALUES(?,?)", (c["text"], cid))
        if chat_id:
            db.execute(
                "INSERT OR IGNORE INTO chat_documents(chat_id, document_id) VALUES(?, ?)",
                (chat_id, doc_id),
            )
    return {
        "id": doc_id,
        "name": name,
        "kind": kind,
        "chunks": len(chunks),
        "chars": len(text),
        "pages": page_count,
        "size_bytes": actual_size,
        "deduplicated": False,
    }


def add_document(name: str, data: bytes, chat_id: Optional[str] = None) -> Dict[str, Any]:
    """Ingest a document (deduplicating by SHA-256) and optionally attach to chat_id."""
    init_db()
    sha = hashlib.sha256(data).hexdigest()
    existing = find_by_hash(sha, chat_id=chat_id)
    if existing:
        return existing

    text, page_count = extract_text(name, data)
    kind = "pdf" if name.lower().endswith(".pdf") else "text"
    return add_text_document(
        name,
        text,
        kind=kind,
        sha=sha,
        page_count=page_count,
        chat_id=chat_id,
        size_bytes=len(data),
    )


def attach_document(chat_id: str, doc_id: str) -> None:
    init_db()
    with connection() as db:
        db.execute(
            "INSERT OR IGNORE INTO chat_documents(chat_id, document_id) VALUES(?, ?)",
            (chat_id, doc_id),
        )


def detach_document(chat_id: str, doc_id: str) -> None:
    init_db()
    with connection() as db:
        db.execute(
            "DELETE FROM chat_documents WHERE chat_id=? AND document_id=?",
            (chat_id, doc_id),
        )


def list_documents(chat_id: Optional[str] = None) -> List[Dict[str, Any]]:
    init_db()
    with connection() as db:
        if chat_id is not None:
            rows = db.execute(
                "SELECT d.*, (SELECT COUNT(*) FROM chunks c WHERE c.document_id=d.id) AS chunks "
                "FROM documents d JOIN chat_documents cd ON cd.document_id=d.id "
                "WHERE cd.chat_id=? ORDER BY cd.attached_at DESC",
                (chat_id,),
            ).fetchall()
        else:
            rows = db.execute(
                "SELECT d.*, (SELECT COUNT(*) FROM chunks c WHERE c.document_id=d.id) AS chunks "
                "FROM documents d ORDER BY d.created_at DESC"
            ).fetchall()
    return [dict(r) for r in rows]


def get_document(doc_id: str) -> Optional[Dict[str, Any]]:
    """Return document metadata and reconstructed extracted text."""
    init_db()
    with connection() as db:
        doc = db.execute("SELECT * FROM documents WHERE id=? LIMIT 1", (doc_id,)).fetchone()
        if not doc:
            return None
        rows = db.execute(
            "SELECT text FROM chunks WHERE document_id=? ORDER BY ordinal ASC",
            (doc_id,),
        ).fetchall()
    d = dict(doc)
    d["chunks"] = len(rows)
    d["text"] = "\n\n".join(r["text"] for r in rows)
    return d


def delete_document(doc_id: str) -> None:
    with connection() as db:
        ids = [r["id"] for r in db.execute("SELECT id FROM chunks WHERE document_id=?", (doc_id,))]
        for cid in ids:
            db.execute("DELETE FROM chunk_fts WHERE chunk_id=?", (cid,))
        db.execute("DELETE FROM documents WHERE id=?", (doc_id,))


def has_documents(chat_id: Optional[str] = None) -> bool:
    init_db()
    with connection() as db:
        if chat_id is not None:
            return (
                db.execute("SELECT 1 FROM chat_documents WHERE chat_id=? LIMIT 1", (chat_id,)).fetchone()
                is not None
            )
        return db.execute("SELECT 1 FROM documents LIMIT 1").fetchone() is not None


# ---- retrieval -------------------------------------------------------------

def retrieve(query: str, k: int = 6, chat_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Hybrid retrieval: vector similarity + keyword (FTS) rescue, scoped to chat_id if given."""
    init_db()
    query = (query or "").strip()
    if not query:
        return []
    with connection() as db:
        if chat_id is not None:
            rows = db.execute(
                "SELECT c.id,c.ordinal,c.text,c.page,c.section,c.embedding,d.id AS doc_id,d.name AS doc_name "
                "FROM chunks c JOIN documents d ON d.id=c.document_id "
                "JOIN chat_documents cd ON cd.document_id=d.id "
                "WHERE cd.chat_id=? ORDER BY cd.attached_at DESC, c.ordinal ASC",
                (chat_id,),
            ).fetchall()
        else:
            rows = db.execute(
                "SELECT c.id,c.ordinal,c.text,c.page,c.section,c.embedding,d.id AS doc_id,d.name AS doc_name "
                "FROM chunks c JOIN documents d ON d.id=c.document_id ORDER BY d.created_at DESC, c.ordinal ASC"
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
    all_items = []
    for r in rows:
        sim = _cosine(qvec, _unpack(r["embedding"])) if qvec and r["embedding"] else 0.0
        rescue = r["id"] in fts_ids
        score = sim + (0.15 if rescue else 0.0)
        item = {
            "id": r["id"],
            "doc_id": r["doc_id"],
            "ordinal": r["ordinal"],
            "text": r["text"],
            "page": r["page"],
            "doc": r["doc_name"],
            "similarity": sim,
            "score": score,
        }
        all_items.append(item)
        if sim >= MIN_SIMILARITY or rescue:
            scored.append(item)
    scored.sort(key=lambda x: -x["score"])

    # If the query is broad/referential (e.g. "evaluate these two studies") and
    # nothing passed MIN_SIMILARITY, fall back to balanced chunks across all docs.
    if not scored:
        by_doc: Dict[str, List[Dict[str, Any]]] = {}
        for item in all_items:
            by_doc.setdefault(item["doc_id"], []).append(item)
        balanced: List[Dict[str, Any]] = []
        idx = 0
        while len(balanced) < k:
            added = False
            for doc_chunks in by_doc.values():
                if idx < len(doc_chunks):
                    balanced.append(doc_chunks[idx])
                    added = True
                    if len(balanced) >= k:
                        break
            if not added:
                break
            idx += 1
        return balanced

    # Ensure every uploaded document is represented when multiple docs exist.
    top = scored[:k]
    present_docs = {c["doc_id"] for c in top}
    all_doc_ids = list(dict.fromkeys(c["doc_id"] for c in all_items))
    if len(all_doc_ids) > 1 and len(present_docs) < len(all_doc_ids):
        missing = [d for d in all_doc_ids if d not in present_docs]
        extra: List[Dict[str, Any]] = []
        for d in missing:
            doc_best = [c for c in all_items if c["doc_id"] == d][:2]
            extra.extend(doc_best)
        keep = max(1, k - len(extra))
        return top[:keep] + extra[: k - keep]
    return top


def evidence_block(chunks: List[Dict[str, Any]]) -> str:
    """Serialize retrieved chunks as cited evidence for the prompt."""
    return "\n".join(
        json.dumps(
            {"citation": f"D{i}", "document": c["doc"], "text": c["text"]},
            ensure_ascii=False,
        )
        for i, c in enumerate(chunks, 1)
    )
