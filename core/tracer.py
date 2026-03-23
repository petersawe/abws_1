"""
ABWS Observability — §7.1 span logging, §7.2 alert thresholds.

Traces every agent invocation as a structured span and persists to Supabase.
Falls back to local JSON log when Supabase is unavailable.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

import httpx

from .secrets import redact_dict, secrets

logger = logging.getLogger("abws.tracer")

# ── Alert thresholds §7.2 ─────────────────────────────────────────────────────

THRESHOLDS = {
    "latency_ms":        30_000,   # 30 s — alert if agent takes longer
    "token_cost_usd":    2.0,      # $2 per single invocation
    "error_rate_pct":    5.0,      # 5 % errors in a rolling window
    "step_budget_pct":   80.0,     # warn when 80 % of step budget consumed
    "daily_spend_usd":   float(os.getenv("ABWS_DAILY_BUDGET_USD", "50")),
}


# ── Span dataclass ────────────────────────────────────────────────────────────

@dataclass
class Span:
    span_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    parent_id: str | None = None
    agent: str = ""
    operation: str = ""
    status: str = "running"          # running | ok | error | hitl_blocked
    started_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    ended_at: str | None = None
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    backend: str = "api"
    model: str = ""
    meta: dict = field(default_factory=dict)
    alerts: list[str] = field(default_factory=list)

    def finish(self, status: str = "ok") -> None:
        self.ended_at = datetime.now(timezone.utc).isoformat()
        self.status = status
        # Auto-check thresholds
        if self.latency_ms > THRESHOLDS["latency_ms"]:
            self.alerts.append(
                f"HIGH_LATENCY {self.latency_ms:.0f}ms > {THRESHOLDS['latency_ms']}ms"
            )
        if self.cost_usd > THRESHOLDS["token_cost_usd"]:
            self.alerts.append(
                f"HIGH_COST ${self.cost_usd:.4f} > ${THRESHOLDS['token_cost_usd']}"
            )

    def to_dict(self) -> dict:
        d = asdict(self)
        return redact_dict(d)  # §8.2 — strip secrets before persisting


# ── Tracer ────────────────────────────────────────────────────────────────────

class Tracer:
    """
    Central observability component.

    • Writes spans to Supabase `traces` table.
    • Falls back to JSONL file when DB unavailable.
    • Sends Slack alerts when thresholds breached.
    """

    def __init__(self):
        self._fallback_log = Path(os.getenv("ABWS_TRACE_LOG", "traces.jsonl"))
        self._daily_spend: float = 0.0
        self._daily_errors: int = 0
        self._daily_calls: int = 0

    @asynccontextmanager
    async def span(
        self,
        agent: str,
        operation: str,
        trace_id: str | None = None,
        parent_id: str | None = None,
        meta: dict | None = None,
    ) -> AsyncIterator[Span]:
        """Context manager that records a span around any async block."""
        s = Span(
            trace_id=trace_id or str(uuid.uuid4()),
            parent_id=parent_id,
            agent=agent,
            operation=operation,
            meta=meta or {},
        )
        t0 = time.monotonic()
        try:
            yield s
            s.latency_ms = (time.monotonic() - t0) * 1000
            s.finish("ok")
        except Exception as exc:
            s.latency_ms = (time.monotonic() - t0) * 1000
            s.finish("error")
            s.meta["error"] = str(exc)
            self._daily_errors += 1
            raise
        finally:
            self._daily_calls += 1
            self._daily_spend += s.cost_usd
            await self._persist(s)
            await self._check_alerts(s)

    # ── Persistence ───────────────────────────────────────────────────────────

    async def _persist(self, span: Span) -> None:
        supabase_url = secrets.get("SUPABASE_URL")
        supabase_key = secrets.get("SUPABASE_SERVICE_KEY")

        if supabase_url and supabase_key:
            try:
                await self._write_supabase(span, supabase_url, supabase_key)
                return
            except Exception as exc:
                logger.warning("supabase write failed, falling back to sqlite: %s", exc)

        # SQLite backend (zero deps, always works)
        try:
            from ..memory.sqlite_store import SQLiteTraceStore
            SQLiteTraceStore().write(span.to_dict())
            return
        except Exception:
            pass

        # Last resort: JSONL file
        with self._fallback_log.open("a") as f:
            f.write(json.dumps(span.to_dict()) + "\n")

    async def _write_supabase(
        self, span: Span, url: str, key: str
    ) -> None:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.post(
                f"{url}/rest/v1/traces",
                headers={
                    "apikey": key,
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                    "Prefer": "return=minimal",
                },
                json=span.to_dict(),
            )
            r.raise_for_status()

    # ── Alerts §7.2 ───────────────────────────────────────────────────────────

    async def _check_alerts(self, span: Span) -> None:
        messages = list(span.alerts)

        # Daily spend check
        if self._daily_spend > THRESHOLDS["daily_spend_usd"]:
            messages.append(
                f"DAILY_BUDGET_EXCEEDED ${self._daily_spend:.2f} > "
                f"${THRESHOLDS['daily_spend_usd']}"
            )

        # Error rate check
        if self._daily_calls >= 10:
            error_pct = (self._daily_errors / self._daily_calls) * 100
            if error_pct > THRESHOLDS["error_rate_pct"]:
                messages.append(
                    f"HIGH_ERROR_RATE {error_pct:.1f}% > {THRESHOLDS['error_rate_pct']}%"
                )

        for msg in messages:
            logger.warning("ALERT [%s/%s]: %s", span.agent, span.operation, msg)
            await self._slack_alert(span, msg)

    async def _slack_alert(self, span: Span, message: str) -> None:
        webhook = secrets.get("SLACK_WEBHOOK_URL")
        if not webhook:
            return
        payload = {
            "text": (
                f":warning: *ABWS Alert*\n"
                f"Agent: `{span.agent}` | Op: `{span.operation}`\n"
                f"Message: {message}\n"
                f"Span: `{span.span_id}`"
            )
        }
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                await client.post(webhook, json=payload)
        except Exception as exc:
            logger.warning("slack alert failed: %s", exc)

    # ── Query helpers ─────────────────────────────────────────────────────────

    async def recent_spans(
        self, agent: str | None = None, limit: int = 50
    ) -> list[dict]:
        """Fetch recent spans — Supabase if configured, else SQLite."""
        url = secrets.get("SUPABASE_URL")
        key = secrets.get("SUPABASE_SERVICE_KEY")
        if url and key:
            try:
                params: dict[str, Any] = {"limit": limit, "order": "started_at.desc"}
                if agent:
                    params["agent"] = f"eq.{agent}"
                async with httpx.AsyncClient(timeout=10) as client:
                    r = await client.get(
                        f"{url}/rest/v1/traces",
                        headers={"apikey": key, "Authorization": f"Bearer {key}"},
                        params=params,
                    )
                    r.raise_for_status()
                    return r.json()
            except Exception:
                pass

        # SQLite fallback
        try:
            from ..memory.sqlite_store import SQLiteTraceStore
            return SQLiteTraceStore().recent(agent=agent, limit=limit)
        except Exception:
            return self._read_local_spans(agent, limit)

    def _read_local_spans(
        self, agent: str | None, limit: int
    ) -> list[dict]:
        if not self._fallback_log.exists():
            return []
        spans = []
        for line in self._fallback_log.read_text().splitlines()[-limit:]:
            try:
                span = json.loads(line)
                if agent is None or span.get("agent") == agent:
                    spans.append(span)
            except json.JSONDecodeError:
                pass
        return list(reversed(spans))[-limit:]


# ── Singleton ─────────────────────────────────────────────────────────────────

tracer = Tracer()


# ── Supabase schema SQL ───────────────────────────────────────────────────────

TRACES_TABLE_SQL = """
-- Run once in Supabase SQL editor
CREATE TABLE IF NOT EXISTS traces (
    span_id      TEXT PRIMARY KEY,
    trace_id     TEXT NOT NULL,
    parent_id    TEXT,
    agent        TEXT NOT NULL,
    operation    TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'running',
    started_at   TIMESTAMPTZ NOT NULL,
    ended_at     TIMESTAMPTZ,
    latency_ms   FLOAT,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    cost_usd     FLOAT DEFAULT 0,
    backend      TEXT DEFAULT 'api',
    model        TEXT,
    meta         JSONB DEFAULT '{}',
    alerts       JSONB DEFAULT '[]'
);

-- Index for dashboard queries
CREATE INDEX IF NOT EXISTS traces_agent_started ON traces (agent, started_at DESC);
CREATE INDEX IF NOT EXISTS traces_trace_id ON traces (trace_id);

-- RLS: each service-role key can read all; restrict anon
ALTER TABLE traces ENABLE ROW LEVEL SECURITY;
CREATE POLICY "service role full access" ON traces
    USING (auth.role() = 'service_role');
"""
