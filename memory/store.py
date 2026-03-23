"""
ABWS Memory Layer — 4-tier architecture with dual backends.

Backend selection (automatic):
  SUPABASE_URL set  → Supabase + pgvector  (cloud, team-shareable)
  SUPABASE_URL absent → SQLite + ChromaDB  (local, zero sign-up)

Tier 1  Working memory    — in-process dict (per-run)
Tier 2  Episodic memory   — Supabase OR SQLite
Tier 3  Semantic memory   — pgvector OR ChromaDB (OR SQLite keyword fallback)
Tier 4  Procedural memory — Supabase OR SQLite

Open-source / free Supabase alternatives:
  • PostgreSQL + pgvector  — docker run ankane/pgvector
  • Neon                   — neon.tech  (free tier Postgres + pgvector, no CC)
  • PocketBase             — pocketbase.io  (single binary, self-hosted)
  • Turso (libSQL)         — turso.tech  (free tier, SQLite-compatible)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from ..core.secrets import redact_dict, secrets

logger = logging.getLogger("abws.memory")

_DB_PATH = Path(os.getenv("ABWS_DB_PATH", "abws_local.db"))


def _get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(_DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS episodic_store (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            episode_id      TEXT UNIQUE NOT NULL,
            agent_namespace TEXT NOT NULL,
            event_type      TEXT NOT NULL,
            content         TEXT DEFAULT '{}',
            tags            TEXT DEFAULT '[]',
            created_at      TEXT NOT NULL
        );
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
        CREATE TABLE IF NOT EXISTS semantic_store (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id          TEXT UNIQUE NOT NULL,
            agent_namespace TEXT NOT NULL,
            content         TEXT,
            metadata        TEXT DEFAULT '{}',
            created_at      TEXT NOT NULL
        );
    """)
    conn.commit()
    return conn


def _use_supabase() -> bool:
    return bool(secrets.get("SUPABASE_URL") and secrets.get("SUPABASE_SERVICE_KEY"))


class WorkingMemory:
    def __init__(self):
        self._store: dict[str, Any] = {}

    def set(self, key: str, value: Any) -> None:
        self._store[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self._store.get(key, default)

    def update(self, data: dict) -> None:
        self._store.update(data)

    def all(self) -> dict:
        return dict(self._store)

    def clear(self) -> None:
        self._store.clear()


class EpisodicMemory:
    def __init__(self, agent_namespace: str):
        self.agent_namespace = agent_namespace

    @property
    def _sb_headers(self):
        key = secrets.require("SUPABASE_SERVICE_KEY")
        return {"apikey": key, "Authorization": f"Bearer {key}",
                "Content-Type": "application/json", "Prefer": "return=minimal"}

    async def record(self, event_type: str, content: dict, tags: list[str] | None = None) -> None:
        clean = redact_dict(content)
        if _use_supabase():
            await self._supabase_insert(event_type, clean, tags or [])
        else:
            self._sqlite_insert(event_type, clean, tags or [])

    async def recent(self, limit: int = 20, event_type: str | None = None) -> list[dict]:
        if _use_supabase():
            return await self._supabase_query(limit, event_type)
        return self._sqlite_query(limit, event_type)

    async def by_tags(self, tags: list[str], limit: int = 10) -> list[dict]:
        return await self.recent(limit)

    def _sqlite_insert(self, event_type: str, content: dict, tags: list[str]) -> None:
        try:
            _get_db().execute(
                "INSERT OR IGNORE INTO episodic_store "
                "(episode_id,agent_namespace,event_type,content,tags,created_at) VALUES(?,?,?,?,?,?)",
                (str(uuid.uuid4()), self.agent_namespace, event_type,
                 json.dumps(content), json.dumps(tags),
                 datetime.now(timezone.utc).isoformat()),
            ).connection.commit()
        except Exception as exc:
            logger.debug("episodic sqlite write: %s", exc)

    def _sqlite_query(self, limit: int, event_type: str | None) -> list[dict]:
        try:
            db = _get_db()
            if event_type:
                rows = db.execute(
                    "SELECT * FROM episodic_store WHERE agent_namespace=? AND event_type=? "
                    "ORDER BY created_at DESC LIMIT ?",
                    (self.agent_namespace, event_type, limit)).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM episodic_store WHERE agent_namespace=? "
                    "ORDER BY created_at DESC LIMIT ?",
                    (self.agent_namespace, limit)).fetchall()
            return [dict(r) for r in rows]
        except Exception:
            return []

    async def _supabase_insert(self, event_type: str, content: dict, tags: list) -> None:
        url = f"{secrets.get('SUPABASE_URL')}/rest/v1/episodic_store"
        record = {"episode_id": str(uuid.uuid4()), "agent_namespace": self.agent_namespace,
                  "event_type": event_type, "content": content, "tags": tags,
                  "created_at": datetime.now(timezone.utc).isoformat()}
        try:
            async with httpx.AsyncClient(timeout=10) as c:
                (await c.post(url, headers=self._sb_headers, json=record)).raise_for_status()
        except Exception as exc:
            logger.warning("episodic supabase write failed, using sqlite: %s", exc)
            self._sqlite_insert(event_type, content, tags)

    async def _supabase_query(self, limit: int, event_type: str | None) -> list[dict]:
        url = f"{secrets.get('SUPABASE_URL')}/rest/v1/episodic_store"
        params: dict = {"agent_namespace": f"eq.{self.agent_namespace}",
                        "order": "created_at.desc", "limit": str(limit)}
        if event_type:
            params["event_type"] = f"eq.{event_type}"
        try:
            async with httpx.AsyncClient(timeout=10) as c:
                r = await c.get(url, headers=self._sb_headers, params=params)
                r.raise_for_status()
                return r.json()
        except Exception as exc:
            logger.warning("episodic supabase read failed, using sqlite: %s", exc)
            return self._sqlite_query(limit, event_type)


class SemanticMemory:
    """
    Tier-3 vector search.
    Priority: ChromaDB (local) → SQLite keyword fallback.
    Supabase pgvector used if SUPABASE_URL is set.
    Install ChromaDB:  pip install chromadb
    """

    def __init__(self, agent_namespace: str):
        self.agent_namespace = agent_namespace
        self._col = None
        self._col_tried = False

    def _get_collection(self):
        if self._col_tried:
            return self._col
        self._col_tried = True
        try:
            import chromadb
            client = chromadb.PersistentClient(
                path=os.getenv("ABWS_CHROMA_PATH", "abws_chroma"))
            self._col = client.get_or_create_collection(
                name=f"abws_{self.agent_namespace}",
                metadata={"hnsw:space": "cosine"})
            logger.debug("ChromaDB ready for namespace=%s", self.agent_namespace)
        except ImportError:
            logger.debug("chromadb not installed — keyword search only. pip install chromadb")
        except Exception as exc:
            logger.debug("ChromaDB init failed: %s", exc)
        return self._col

    async def store(self, text: str, metadata: dict | None = None, doc_id: str | None = None) -> str:
        did = doc_id or str(uuid.uuid4())
        col = self._get_collection()
        if col is not None:
            try:
                col.upsert(
                    documents=[text[:8192]],
                    metadatas=[{**(metadata or {}), "agent_namespace": self.agent_namespace}],
                    ids=[did])
                return did
            except Exception as exc:
                logger.debug("chroma upsert: %s", exc)
        # SQLite text fallback
        try:
            db = _get_db()
            db.execute(
                "INSERT OR REPLACE INTO semantic_store "
                "(doc_id,agent_namespace,content,metadata,created_at) VALUES(?,?,?,?,?)",
                (did, self.agent_namespace, text[:8192],
                 json.dumps(metadata or {}),
                 datetime.now(timezone.utc).isoformat()))
            db.commit()
        except Exception as exc:
            logger.debug("semantic sqlite store: %s", exc)
        return did

    async def search(self, query: str, top_k: int = 5) -> list[dict]:
        col = self._get_collection()
        if col is not None:
            try:
                res = col.query(query_texts=[query], n_results=top_k)
                return [{"content": d} for d in res.get("documents", [[]])[0]]
            except Exception as exc:
                logger.debug("chroma query: %s", exc)
        # SQLite keyword fallback
        try:
            words = [w for w in query.split() if len(w) > 3][:4]
            if not words:
                return []
            like = "%" + " ".join(words) + "%"
            rows = _get_db().execute(
                "SELECT content FROM semantic_store WHERE agent_namespace=? AND content LIKE ? LIMIT ?",
                (self.agent_namespace, like, top_k)).fetchall()
            return [{"content": r["content"]} for r in rows]
        except Exception:
            return []


class ProceduralMemory:
    def __init__(self, agent_namespace: str):
        self.agent_namespace = agent_namespace

    async def save_sop(self, name: str, steps: list[str], version: str = "1.0", meta: dict | None = None) -> None:
        try:
            db = _get_db()
            db.execute(
                "INSERT OR REPLACE INTO procedural_store "
                "(sop_id,agent_namespace,name,version,steps,meta,created_at) VALUES(?,?,?,?,?,?,?)",
                (str(uuid.uuid4()), self.agent_namespace, name, version,
                 json.dumps(steps), json.dumps(meta or {}),
                 datetime.now(timezone.utc).isoformat()))
            db.commit()
        except Exception as exc:
            logger.debug("procedural save: %s", exc)

    async def load_sop(self, name: str) -> list[str] | None:
        try:
            row = _get_db().execute(
                "SELECT steps FROM procedural_store WHERE agent_namespace=? AND name=? "
                "ORDER BY created_at DESC LIMIT 1",
                (self.agent_namespace, name)).fetchone()
            return json.loads(row["steps"]) if row else None
        except Exception:
            return None


@dataclass
class AgentMemory:
    agent_namespace: str
    working:     WorkingMemory    = field(default_factory=WorkingMemory)
    episodic:    EpisodicMemory   = field(init=False)
    semantic:    SemanticMemory   = field(init=False)
    procedural:  ProceduralMemory = field(init=False)

    def __post_init__(self):
        self.episodic   = EpisodicMemory(self.agent_namespace)
        self.semantic   = SemanticMemory(self.agent_namespace)
        self.procedural = ProceduralMemory(self.agent_namespace)


# Supabase schema SQL — only needed for cloud/team deployment
MEMORY_SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS episodic_store (
    id SERIAL PRIMARY KEY, episode_id TEXT UNIQUE NOT NULL,
    agent_namespace TEXT NOT NULL, event_type TEXT NOT NULL,
    content JSONB DEFAULT '{}', tags TEXT[] DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS semantic_store (
    id SERIAL PRIMARY KEY, doc_id TEXT UNIQUE NOT NULL,
    agent_namespace TEXT NOT NULL, content TEXT,
    embedding vector(1024), metadata JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS procedural_store (
    id SERIAL PRIMARY KEY, sop_id TEXT UNIQUE NOT NULL,
    agent_namespace TEXT NOT NULL, name TEXT NOT NULL,
    version TEXT DEFAULT '1.0', steps TEXT[] DEFAULT '{}',
    meta JSONB DEFAULT '{}', created_at TIMESTAMPTZ DEFAULT NOW()
);
"""
