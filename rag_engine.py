"""
RAG Engine
----------
• Loads .md / .txt documents from a directory
• Chunks them, embeds with sentence-transformers (all-MiniLM-L6-v2)
• Stores vectors in a local SQLite DB (sqlite-vec)
• At query time: retrieves top-k chunks and generates an answer
  using a Hugging Face text-generation model (google/flan-t5-base by default)
"""

import hashlib
import logging
import os
import re
import sqlite3
from pathlib import Path
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
EMBED_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
GEN_MODEL     = "google/flan-t5-base"          # ~250 MB, runs on CPU
CHUNK_SIZE    = 300    # words per chunk
CHUNK_OVERLAP = 50     # overlapping words for context continuity
TOP_K         = 3      # chunks retrieved per query
DB_PATH       = "rag_cache.db"


class RAGEngine:
    def __init__(self, docs_dir: str = "knowledge_base"):
        self.docs_dir = Path(docs_dir)
        self.db_path  = DB_PATH

        logger.info("Loading embedding model …")
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.embed_dim = self.embedder.get_sentence_embedding_dimension()

        logger.info("Loading generation model …")
        self.generator = pipeline(
            "text2text-generation",
            model=GEN_MODEL,
            max_new_tokens=256,
        )

        self._init_db()
        self._load_documents()

    # ── Database ──────────────────────────────────────────────────────────────

    def _init_db(self):
        """Create tables for chunks + embeddings."""
        con = sqlite3.connect(self.db_path)
        con.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                source    TEXT,
                text      TEXT,
                hash      TEXT UNIQUE,
                embedding BLOB
            )
        """)
        con.commit()
        con.close()

    # ── Document Loading & Chunking ───────────────────────────────────────────

    def _load_documents(self):
        """Scan docs_dir, chunk new files, embed and store."""
        files = list(self.docs_dir.glob("*.md")) + list(self.docs_dir.glob("*.txt"))
        if not files:
            logger.warning("No .md/.txt files found in %s", self.docs_dir)
            return

        for path in files:
            raw = path.read_text(encoding="utf-8")
            chunks = self._chunk_text(raw, path.name)
            new = 0
            for chunk in chunks:
                if self._store_chunk(chunk):
                    new += 1
            logger.info("%s → %d chunks (%d new)", path.name, len(chunks), new)

    def _chunk_text(self, text: str, source: str) -> list[dict]:
        """Split text into overlapping word-based chunks."""
        # Strip markdown headings / special chars for cleaner chunks
        clean = re.sub(r"#+ ", "", text)
        words = clean.split()
        chunks = []
        start = 0
        while start < len(words):
            end = min(start + CHUNK_SIZE, len(words))
            chunk_text = " ".join(words[start:end])
            chunks.append({"source": source, "text": chunk_text})
            if end == len(words):
                break
            start += CHUNK_SIZE - CHUNK_OVERLAP
        return chunks

    def _store_chunk(self, chunk: dict) -> bool:
        """Embed and store chunk if not already present. Returns True if new."""
        h = hashlib.md5(chunk["text"].encode()).hexdigest()
        con = sqlite3.connect(self.db_path)
        exists = con.execute("SELECT 1 FROM chunks WHERE hash=?", (h,)).fetchone()
        if exists:
            con.close()
            return False

        emb = self.embedder.encode(chunk["text"], normalize_embeddings=True)
        con.execute(
            "INSERT INTO chunks (source, text, hash, embedding) VALUES (?, ?, ?, ?)",
            (chunk["source"], chunk["text"], h, emb.astype(np.float32).tobytes()),
        )
        con.commit()
        con.close()
        return True

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def _retrieve(self, query: str, top_k: int = TOP_K) -> list[dict]:
        """Embed query, cosine-search all stored chunks, return top-k."""
        q_emb = self.embedder.encode(query, normalize_embeddings=True).astype(np.float32)

        con = sqlite3.connect(self.db_path)
        rows = con.execute("SELECT source, text, embedding FROM chunks").fetchall()
        con.close()

        if not rows:
            return []

        scored = []
        for source, text, emb_bytes in rows:
            chunk_emb = np.frombuffer(emb_bytes, dtype=np.float32)
            score = float(np.dot(q_emb, chunk_emb))          # cosine similarity (both normalised)
            scored.append({"source": source, "text": text, "score": score})

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    # ── Generation ────────────────────────────────────────────────────────────

    def _build_prompt(self, query: str, chunks: list[dict], history: list[dict]) -> str:
        context = "\n\n".join([f"[{c['source']}]\n{c['text']}" for c in chunks])

        history_text = ""
        if history:
            turns = []
            for h in history[-3:]:
                role = "User" if h["role"] == "user" else "Assistant"
                turns.append(f"{role}: {h['content']}")
            history_text = "\nConversation so far:\n" + "\n".join(turns) + "\n"

        prompt = (
            f"Answer the question using only the context below. "
            f"If the answer is not in the context, say 'I don't have that information.'\n\n"
            f"Context:\n{context}\n"
            f"{history_text}\n"
            f"Question: {query}\n"
            f"Answer:"
        )
        return prompt

    # ── Public API ────────────────────────────────────────────────────────────

    def query(
        self,
        question: str,
        history: Optional[list[dict]] = None,
        return_sources: bool = False,
    ) -> tuple[str, list[dict]]:
        """
        Returns (answer_text, retrieved_chunks).
        Chunks are always returned so callers can optionally show sources.
        """
        chunks = self._retrieve(question)

        if not chunks:
            return (
                "⚠️ My knowledge base is empty. Please add documents to the `knowledge_base/` folder.",
                [],
            )

        prompt = self._build_prompt(question, chunks, history or [])

        result = self.generator(prompt, max_new_tokens=256, do_sample=False)
        answer = result[0]["generated_text"].strip()

        return answer, chunks
