"""
ABWS Local SQLite Backend — zero cloud dependencies.

Drop-in replacement for Supabase memory when SUPABASE_URL is not set.
Uses Python's built-in sqlite3 — no extra packages needed.

Covers all 4 memory tiers:
  Tier 1  WorkingMemory    — unchanged (in-process dict)
  Tier 2  EpisodicMemory   — SQLite table: episodic_store
  Tier 3  SemanticMemory   — SQLite table: semantic_store (cosine sim via numpy if available)
  Tier 4  ProceduralMemory — SQLite table: procedural_store

Trace store:
  traces          — mirrors Supabase traces table
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger("abws.sqlite")

# Default DB path — override with ABWS_SQLITE_PATH
_DEFAULT_DB = os.getenv("ABWS_SQLITE_PATH", "abws_local.db")


# ── Connection helper ─────────────────────────────────────────────────────────

@contextmanager
def _conn(db_path: str = _DEFAULT_DB):
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


# ── Schema bootstrap ──────────────────────────────────────────────────────────

def init_db(db_path: str = _DEFAULT_DB) -> None:
    """Create all tables if they don't exist. Safe to call multiple times."""
    with _conn(db_path) as con:
        con.executescript("""
            CREATE TABLE IF NOT EXISTS episodic_store (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id      TEXT UNIQUE NOT NULL,
                agent_namespace TEXT NOT NULL,
                event_type      TEXT NOT NULL,
                content         TEXT DEFAULT '{}',
                tags            TEXT DEFAULT '[]',
                created_at      TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS ep_ns  ON episodic_store(agent_namespace);
            CREATE INDEX IF NOT EXISTS ep_evt ON episodic_store(event_type);

            CREATE TABLE IF NOT EXISTS semantic_store (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id          TEXT UNIQUE NOT NULL,
                agent_namespace TEXT NOT NULL,
                content         TEXT,
                embedding       TEXT DEFAULT '[]',
                metadata        TEXT DEFAULT '{}',
                created_at      TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS sem_ns ON semantic_store(agent_namespace);

            CREATE TABLE IF NOT EXISTS procedural_store (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                sop_id          TEXT UNIQUE NOT NULL,
                agent_namespace TEXT NOT NULL,
                name            TEXT NOT NULL,
                version         TEXT DEFAULT '1.0',
                steps           TEXT DEFAULT '[]',
                meta            TEXT DEFAULT '{}',
                created_at      TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS traces (
                span_id         TEXT PRIMARY KEY,
                trace_id        TEXT NOT NULL,
                parent_id       TEXT,
                agent           TEXT NOT NULL,
                operation       TEXT NOT NULL,
                status          TEXT NOT NULL DEFAULT 'running',
                started_at      TEXT NOT NULL,
                ended_at        TEXT,
                latency_ms      REAL,
                input_tokens    INTEGER DEFAULT 0,
                output_tokens   INTEGER DEFAULT 0,
                cost_usd        REAL DEFAULT 0,
                backend         TEXT DEFAULT 'api',
                model           TEXT,
                meta            TEXT DEFAULT '{}',
                alerts          TEXT DEFAULT '[]'
            );
            CREATE INDEX IF NOT EXISTS tr_agent ON traces(agent, started_at);
        """)
    logger.debug("SQLite DB ready at %s", db_path)


# ── Episodic memory ───────────────────────────────────────────────────────────

class SQLiteEpisodicMemory:
    def __init__(self, agent_namespace: str, db_path: str = _DEFAULT_DB):
        self.ns = agent_namespace
        self.db = db_path
        init_db(db_path)

    async def record(self, event_type: str, content: dict, tags: list[str] | None = None) -> Any:
        from ..core.secrets import redact_dict
        ep_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        with _conn(self.db) as con:
            con.execute(
                "INSERT OR IGNORE INTO episodic_store "
                "(episode_id, agent_namespace, event_type, content, tags, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (ep_id, self.ns, event_type,
                 json.dumps(redact_dict(content)),
                 json.dumps(tags or []), now),
            )
        logger.debug("episodic: recorded %s/%s", self.ns, event_type)

    async def recent(self, limit: int = 20, event_type: str | None = None) -> list[dict]:
        with _conn(self.db) as con:
            if event_type:
                rows = con.execute(
                    "SELECT * FROM episodic_store WHERE agent_namespace=? AND event_type=? "
                    "ORDER BY created_at DESC LIMIT ?",
                    (self.ns, event_type, limit),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM episodic_store WHERE agent_namespace=? "
                    "ORDER BY created_at DESC LIMIT ?",
                    (self.ns, limit),
                ).fetchall()
        return [_row_to_dict(r) for r in rows]

    async def by_tags(self, tags: list[str], limit: int = 10) -> list[dict]:
        # SQLite: check if any tag is in the JSON array
        results = []
        with _conn(self.db) as con:
            rows = con.execute(
                "SELECT * FROM episodic_store WHERE agent_namespace=? "
                "ORDER BY created_at DESC",
                (self.ns,),
            ).fetchall()
        for row in rows:
            row_tags = json.loads(row["tags"] or "[]")
            if any(t in row_tags for t in tags):
                results.append(_row_to_dict(row))
                if len(results) >= limit:
                    break
        return results


# ── Semantic memory ───────────────────────────────────────────────────────────

class SQLiteSemanticMemory:
    """
    Vector search via cosine similarity.
    Uses numpy if available; falls back to pure-Python dot product.
    Acceptable for small corpora (<10K docs). For production scale, use pgvector.
    """

    def __init__(self, agent_namespace: str, db_path: str = _DEFAULT_DB):
        self.ns = agent_namespace
        self.db = db_path
        init_db(db_path)
        self._embed_mode = os.getenv("ABWS_INFERENCE_MODE", "api")

    async def store(self, text: str, metadata: dict | None = None, doc_id: str | None = None) -> str:
        embedding = await self._embed(text)
        did = doc_id or str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        with _conn(self.db) as con:
            con.execute(
                "INSERT OR REPLACE INTO semantic_store "
                "(doc_id, agent_namespace, content, embedding, metadata, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (did, self.ns, text[:8192],
                 json.dumps(embedding),
                 json.dumps(metadata or {}), now),
            )
        return did

    async def search(self, query: str, top_k: int = 5) -> list[dict]:
        q_emb = await self._embed(query)
        if not q_emb or all(v == 0.0 for v in q_emb):
            # No embedding available — fall back to simple keyword search
            return await self._keyword_search(query, top_k)

        with _conn(self.db) as con:
            rows = con.execute(
                "SELECT doc_id, content, metadata, embedding FROM semantic_store "
                "WHERE agent_namespace=?",
                (self.ns,),
            ).fetchall()

        scored = []
        for row in rows:
            try:
                emb = json.loads(row["embedding"] or "[]")
                sim = _cosine(q_emb, emb)
                scored.append({
                    "doc_id": row["doc_id"],
                    "content": row["content"],
                    "metadata": json.loads(row["metadata"] or "{}"),
                    "similarity": sim,
                })
            except Exception:
                pass

        scored.sort(key=lambda x: x["similarity"], reverse=True)
        return scored[:top_k]

    async def _keyword_search(self, query: str, top_k: int) -> list[dict]:
        words = query.lower().split()
        with _conn(self.db) as con:
            rows = con.execute(
                "SELECT doc_id, content, metadata FROM semantic_store "
                "WHERE agent_namespace=? ORDER BY created_at DESC LIMIT 100",
                (self.ns,),
            ).fetchall()
        scored = []
        for row in rows:
            content = (row["content"] or "").lower()
            score = sum(1 for w in words if w in content)
            if score > 0:
                scored.append({
                    "doc_id": row["doc_id"],
                    "content": row["content"],
                    "metadata": json.loads(row["metadata"] or "{}"),
                    "similarity": score / len(words),
                })
        scored.sort(key=lambda x: x["similarity"], reverse=True)
        return scored[:top_k]

    async def _embed(self, text: str) -> list[float]:
        if self._embed_mode == "ollama":
            return await self._embed_ollama(text)
        # No API key for embeddings in local mode — use TF-IDF-style hash embedding
        return _hash_embed(text)

    async def _embed_ollama(self, text: str) -> list[float]:
        import httpx
        host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        model = os.getenv("ABWS_EMBED_MODEL", "mxbai-embed-large")
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                r = await client.post(
                    f"{host}/api/embeddings",
                    json={"model": model, "prompt": text[:8192]},
                )
                if r.status_code == 200:
                    return r.json().get("embedding", [])
        except Exception as exc:
            logger.debug("ollama embed failed: %s — using hash fallback", exc)
        return _hash_embed(text)


# ── Procedural memory ─────────────────────────────────────────────────────────

class SQLiteProceduralMemory:
    def __init__(self, agent_namespace: str, db_path: str = _DEFAULT_DB):
        self.ns = agent_namespace
        self.db = db_path
        init_db(db_path)

    async def save_sop(self, name: str, steps: list[str], version: str = "1.0", meta: dict | None = None) -> None:
        with _conn(self.db) as con:
            con.execute(
                "INSERT OR REPLACE INTO procedural_store "
                "(sop_id, agent_namespace, name, version, steps, meta, created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (str(uuid.uuid4()), self.ns, name, version,
                 json.dumps(steps), json.dumps(meta or {}),
                 datetime.now(timezone.utc).isoformat()),
            )

    async def load_sop(self, name: str) -> list[str] | None:
        with _conn(self.db) as con:
            row = con.execute(
                "SELECT steps FROM procedural_store WHERE agent_namespace=? AND name=? "
                "ORDER BY created_at DESC LIMIT 1",
                (self.ns, name),
            ).fetchone()
        return json.loads(row["steps"]) if row else None


# ── Trace store ───────────────────────────────────────────────────────────────

class SQLiteTraceStore:
    def __init__(self, db_path: str = _DEFAULT_DB):
        self.db = db_path
        init_db(db_path)

    def write(self, span_dict: dict) -> None:
        with _conn(self.db) as con:
            con.execute(
                "INSERT OR REPLACE INTO traces "
                "(span_id, trace_id, parent_id, agent, operation, status, "
                " started_at, ended_at, latency_ms, input_tokens, output_tokens, "
                " cost_usd, backend, model, meta, alerts) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    span_dict.get("span_id"),
                    span_dict.get("trace_id"),
                    span_dict.get("parent_id"),
                    span_dict.get("agent"),
                    span_dict.get("operation"),
                    span_dict.get("status", "ok"),
                    span_dict.get("started_at"),
                    span_dict.get("ended_at"),
                    span_dict.get("latency_ms"),
                    span_dict.get("input_tokens", 0),
                    span_dict.get("output_tokens", 0),
                    span_dict.get("cost_usd", 0.0),
                    span_dict.get("backend", "ollama"),
                    span_dict.get("model", ""),
                    json.dumps(span_dict.get("meta", {})),
                    json.dumps(span_dict.get("alerts", [])),
                ),
            )

    def recent(self, agent: str | None = None, limit: int = 50) -> list[dict]:
        with _conn(self.db) as con:
            if agent:
                rows = con.execute(
                    "SELECT * FROM traces WHERE agent=? ORDER BY started_at DESC LIMIT ?",
                    (agent, limit),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM traces ORDER BY started_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [_row_to_dict(r) for r in rows]


# ── AgentMemory SQLite bundle ─────────────────────────────────────────────────

class SQLiteAgentMemory:
    """All 4 tiers backed by local SQLite."""

    def __init__(self, agent_namespace: str, db_path: str = _DEFAULT_DB):
        self.agent_namespace = agent_namespace
        from ..memory.store import WorkingMemory
        self.working    = WorkingMemory()
        self.episodic   = SQLiteEpisodicMemory(agent_namespace, db_path)
        self.semantic   = SQLiteSemanticMemory(agent_namespace, db_path)
        self.procedural = SQLiteProceduralMemory(agent_namespace, db_path)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    for field in ("content", "tags", "embedding", "metadata", "meta", "alerts", "steps"):
        if field in d and isinstance(d[field], str):
            try:
                d[field] = json.loads(d[field])
            except (json.JSONDecodeError, TypeError):
                pass
    return d


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    try:
        import numpy as np
        av, bv = np.array(a, dtype=float), np.array(b, dtype=float)
        na, nb = np.linalg.norm(av), np.linalg.norm(bv)
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(av, bv) / (na * nb))
    except ImportError:
        # Pure Python fallback
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(x * x for x in b))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)


def _hash_embed(text: str, dim: int = 256) -> list[float]:
    """
    Deterministic hash-based pseudo-embedding.
    No external service needed. Works for keyword-level similarity.
    For production semantic search, use Ollama mxbai-embed-large or Voyage AI.
    """
    import hashlib
    vec = [0.0] * dim
    words = text.lower().split()
    for i, word in enumerate(words):
        h = int(hashlib.md5(word.encode()).hexdigest(), 16)
        idx = h % dim
        vec[idx] += 1.0 / (i + 1)   # positional decay
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]
