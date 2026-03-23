"""
ABWS HITL Gate Manager — Human-in-the-Loop checkpoint controller.

Gates:
  HITL-01  Before GitHub repo creation        (Product Builder)
  HITL-02  Before first production deploy      (Product Builder)
  HITL-03  Before ALL Stripe write operations  (Revenue Ops) — dry-run mandatory first
  HITL-04  Before any content publish          (Content Engine)
  HITL-GEN Confidence < 0.70 or scope expansion

Approval channels: CLI (default) | Slack interactive | email (future)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Coroutine

import httpx

from .secrets import secrets
from .tracer import tracer

logger = logging.getLogger("abws.hitl")


# ── Gate IDs ──────────────────────────────────────────────────────────────────

class GateID(str, Enum):
    REPO_CREATE  = "HITL-01"   # Product Builder — repo creation
    PROD_DEPLOY  = "HITL-02"   # Product Builder — production deploy
    STRIPE_WRITE = "HITL-03"   # Revenue Ops — any Stripe mutation
    CONTENT_PUB  = "HITL-04"   # Content Engine — publish action
    CONFIDENCE   = "HITL-GEN"  # Low confidence / scope expansion


# ── Gate request/response ─────────────────────────────────────────────────────

@dataclass
class GateRequest:
    gate_id: GateID
    agent: str
    action: str                     # Human-readable description of the action
    payload: dict                   # Data to show the reviewer
    dry_run_result: dict | None = None   # Required for HITL-03
    confidence: float | None = None
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    requested_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict:
        return {
            "request_id":    self.request_id,
            "gate_id":       self.gate_id.value,
            "agent":         self.agent,
            "action":        self.action,
            "payload":       self.payload,
            "dry_run_result": self.dry_run_result,
            "confidence":    self.confidence,
            "requested_at":  self.requested_at,
        }


@dataclass
class GateResponse:
    request_id: str
    approved: bool
    reviewer: str = "system"
    reason: str = ""
    reviewed_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class HITLBlocked(Exception):
    """Raised when a HITL gate is not approved."""
    def __init__(self, gate: GateRequest, reason: str = ""):
        self.gate = gate
        self.reason = reason
        super().__init__(
            f"[{gate.gate_id.value}] Action blocked: '{gate.action}'. "
            f"Reason: {reason or 'not approved'}"
        )


# ── Gate manager ──────────────────────────────────────────────────────────────

class HITLGateManager:
    """
    Manages all HITL gates across the ABWS pipeline.

    In CLI mode: prompts the operator interactively.
    In auto-approve mode (ABWS_ENV=test): auto-approves for test suites only.
    In Slack mode: sends interactive approval request and polls for response.
    """

    def __init__(self):
        self._channel = os.getenv("ABWS_HITL_CHANNEL", "cli")
        self._auto_approve_env = os.getenv("ABWS_ENV", "development") == "test"
        self._pending: dict[str, GateRequest] = {}

    async def check(self, request: GateRequest) -> GateResponse:
        """
        Trigger a HITL gate.
        Returns GateResponse(approved=True) or raises HITLBlocked.
        """
        # HITL-03 requires dry_run_result to be populated first
        if request.gate_id == GateID.STRIPE_WRITE and request.dry_run_result is None:
            raise ValueError(
                "HITL-03 requires dry_run_result. "
                "Execute Stripe dry-run before calling check()."
            )

        self._pending[request.request_id] = request
        logger.info(
            "HITL gate %s triggered by agent=%s action='%s'",
            request.gate_id.value, request.agent, request.action,
        )

        async with tracer.span(
            agent=request.agent,
            operation=f"hitl.{request.gate_id.value}",
            meta=request.to_dict(),
        ) as span:
            if self._auto_approve_env:
                response = GateResponse(
                    request_id=request.request_id,
                    approved=True,
                    reviewer="auto-test",
                    reason="ABWS_ENV=test auto-approve",
                )
            elif self._channel == "slack":
                response = await self._slack_gate(request)
            else:
                response = await self._cli_gate(request)

            span.status = "ok" if response.approved else "hitl_blocked"
            span.meta["approved"] = response.approved
            span.meta["reviewer"] = response.reviewer

        del self._pending[request.request_id]

        if not response.approved:
            raise HITLBlocked(request, response.reason)

        logger.info(
            "HITL gate %s APPROVED by %s",
            request.gate_id.value, response.reviewer,
        )
        return response

    # ── CLI mode ──────────────────────────────────────────────────────────────

    async def _cli_gate(self, req: GateRequest) -> GateResponse:
        """Block on stdin for operator approval."""
        print("\n" + "═" * 60)
        print(f"  ⚠  HITL GATE  {req.gate_id.value}")
        print("═" * 60)
        print(f"  Agent  : {req.agent}")
        print(f"  Action : {req.action}")
        if req.confidence is not None:
            print(f"  Confidence: {req.confidence:.0%}")
        print(f"\n  Payload:")
        for k, v in req.payload.items():
            print(f"    {k}: {json.dumps(v)[:120]}")
        if req.dry_run_result:
            print(f"\n  Dry-run result:")
            for k, v in req.dry_run_result.items():
                print(f"    {k}: {json.dumps(v)[:120]}")
        print("═" * 60)

        # Run blocking input in thread pool to avoid blocking event loop
        answer = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: input("  Approve? [y/N] > ").strip().lower(),
        )
        approved = answer in ("y", "yes")
        reason = ""
        if not approved:
            reason = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: input("  Rejection reason (optional): ").strip(),
            )
        print("═" * 60 + "\n")
        return GateResponse(
            request_id=req.request_id,
            approved=approved,
            reviewer="operator-cli",
            reason=reason,
        )

    # ── Slack mode ────────────────────────────────────────────────────────────

    async def _slack_gate(self, req: GateRequest) -> GateResponse:
        """
        Post an approval request to Slack and poll Supabase for the response.
        Requires ABWS_HITL_APPROVAL_TABLE in Supabase.
        Times out after ABWS_HITL_TIMEOUT_SECONDS (default 3600).
        """
        webhook = secrets.require("SLACK_WEBHOOK_URL")
        timeout = int(os.getenv("ABWS_HITL_TIMEOUT_SECONDS", "3600"))

        payload_lines = "\n".join(
            f"  • *{k}*: `{json.dumps(v)[:80]}`" for k, v in req.payload.items()
        )
        dry_run_lines = ""
        if req.dry_run_result:
            dry_run_lines = "\n*Dry-run result:*\n" + "\n".join(
                f"  • *{k}*: `{json.dumps(v)[:80]}`"
                for k, v in req.dry_run_result.items()
            )

        slack_body = {
            "text": (
                f":warning: *HITL Gate {req.gate_id.value}*\n"
                f"Agent: `{req.agent}` | Action: `{req.action}`\n"
                f"{payload_lines}{dry_run_lines}\n\n"
                f"Request ID: `{req.request_id}`\n"
                f"Reply with `approve {req.request_id}` or `reject {req.request_id}` "
                f"in the ABWS approval channel."
            )
        }

        async with httpx.AsyncClient(timeout=10) as client:
            await client.post(webhook, json=slack_body)

        # Poll Supabase approvals table
        return await self._poll_supabase_approval(req, timeout)

    async def _poll_supabase_approval(
        self, req: GateRequest, timeout: int
    ) -> GateResponse:
        """Poll Supabase `hitl_approvals` table until approved/rejected or timeout."""
        url = secrets.get("SUPABASE_URL")
        key = secrets.get("SUPABASE_SERVICE_KEY")
        if not url or not key:
            raise RuntimeError("Supabase not configured; cannot use Slack HITL mode")

        deadline = asyncio.get_event_loop().time() + timeout
        while asyncio.get_event_loop().time() < deadline:
            await asyncio.sleep(10)
            async with httpx.AsyncClient(timeout=10) as client:
                r = await client.get(
                    f"{url}/rest/v1/hitl_approvals",
                    headers={"apikey": key, "Authorization": f"Bearer {key}"},
                    params={"request_id": f"eq.{req.request_id}", "limit": "1"},
                )
                rows = r.json()
                if rows:
                    row = rows[0]
                    return GateResponse(
                        request_id=req.request_id,
                        approved=row.get("approved", False),
                        reviewer=row.get("reviewer", "slack"),
                        reason=row.get("reason", ""),
                    )

        logger.warning("HITL gate %s timed out after %ds", req.gate_id.value, timeout)
        return GateResponse(
            request_id=req.request_id,
            approved=False,
            reviewer="timeout",
            reason=f"No response within {timeout}s",
        )


# ── Singleton ─────────────────────────────────────────────────────────────────

hitl = HITLGateManager()


# ── Convenience helpers ───────────────────────────────────────────────────────

async def require_approval(
    gate_id: GateID,
    agent: str,
    action: str,
    payload: dict,
    dry_run_result: dict | None = None,
    confidence: float | None = None,
) -> GateResponse:
    """Shortcut: create a GateRequest and run it through the singleton manager."""
    req = GateRequest(
        gate_id=gate_id,
        agent=agent,
        action=action,
        payload=payload,
        dry_run_result=dry_run_result,
        confidence=confidence,
    )
    return await hitl.check(req)


# ── Supabase schema SQL ───────────────────────────────────────────────────────

HITL_TABLE_SQL = """
-- Slack HITL approval table
CREATE TABLE IF NOT EXISTS hitl_approvals (
    id          SERIAL PRIMARY KEY,
    request_id  TEXT NOT NULL UNIQUE,
    approved    BOOLEAN NOT NULL,
    reviewer    TEXT,
    reason      TEXT,
    created_at  TIMESTAMPTZ DEFAULT NOW()
);
ALTER TABLE hitl_approvals ENABLE ROW LEVEL SECURITY;
CREATE POLICY "service role full access" ON hitl_approvals
    USING (auth.role() = 'service_role');
"""
