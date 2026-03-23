"""
ABWS Base Agent — abstract base class for all 9 specialist agents.

Every agent gets:
  • InferenceClient  (API or Ollama, role-specific model)
  • AgentMemory      (4-tier: working, episodic, semantic, procedural)
  • Tracer           (span logging, cost tracking)
  • InputSanitizer   (injection defence)
  • HITLGateManager  (irreversible action gates)
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

from ..core.guard import sanitizer, InjectionError
from ..core.hitl import hitl, GateID, GateRequest, require_approval
from ..core.inference import InferenceClient, InferenceResponse
from ..core.tracer import tracer
from ..memory.store import AgentMemory

logger = logging.getLogger("abws.agent")

CONFIDENCE_THRESHOLD = 0.70   # Below this → trigger HITL-GEN


class BaseAgent(ABC):
    """
    Abstract base class.  Subclass and implement `run()`.

    Example:
        class MyAgent(BaseAgent):
            ROLE = "market"
            SYSTEM_PROMPT = "You are the Market Intelligence Agent..."

            async def run(self, task: str, context: dict) -> dict:
                async with self.span("analyse"):
                    resp = await self.infer([{"role": "user", "content": task}])
                    return {"analysis": resp.text}
    """

    ROLE: str = "base"
    SYSTEM_PROMPT: str = "You are an ABWS specialist agent."

    def __init__(
        self,
        mode: str | None = None,
        system: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.2,
    ):
        self.llm = InferenceClient(
            agent_role=self.ROLE,
            mode=mode,
            system=system or self.SYSTEM_PROMPT,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        self.memory = AgentMemory(agent_namespace=self.ROLE)
        self._trace_id: str | None = None

    # ── Inference ─────────────────────────────────────────────────────────────

    async def infer(
        self,
        messages: list[dict],
        system: str | None = None,
        max_tokens: int | None = None,
    ) -> InferenceResponse:
        """Sanitise inputs, call LLM, track cost in working memory."""
        safe_messages = sanitizer.wrap_messages(messages)
        resp = await self.llm.complete(
            safe_messages, system=system, max_tokens=max_tokens
        )
        # Accumulate cost in working memory for budget tracking
        prev_cost = self.memory.working.get("accumulated_cost_usd", 0.0)
        self.memory.working.set("accumulated_cost_usd", prev_cost + resp.cost_usd)
        return resp

    # ── Tracing ───────────────────────────────────────────────────────────────

    def span(self, operation: str, meta: dict | None = None):
        """Shorthand for `tracer.span(agent=self.ROLE, ...)`."""
        return tracer.span(
            agent=self.ROLE,
            operation=operation,
            trace_id=self._trace_id,
            meta=meta,
        )

    # ── HITL helpers ──────────────────────────────────────────────────────────

    async def gate(
        self,
        gate_id: GateID,
        action: str,
        payload: dict,
        dry_run_result: dict | None = None,
        confidence: float | None = None,
    ) -> None:
        """Trigger a HITL gate. Raises HITLBlocked if not approved."""
        await require_approval(
            gate_id=gate_id,
            agent=self.ROLE,
            action=action,
            payload=payload,
            dry_run_result=dry_run_result,
            confidence=confidence,
        )

    async def confidence_gate(self, confidence: float, context: dict) -> None:
        """Trigger HITL-GEN if confidence is below threshold."""
        if confidence < CONFIDENCE_THRESHOLD:
            await self.gate(
                gate_id=GateID.CONFIDENCE,
                action="Low-confidence output — human review required",
                payload={"confidence": confidence, **context},
                confidence=confidence,
            )

    # ── Memory helpers ────────────────────────────────────────────────────────

    async def remember(self, event_type: str, content: dict, tags: list[str] | None = None):
        """Record an episode in episodic memory."""
        await self.memory.episodic.record(event_type, content, tags)

    async def recall(self, query: str, top_k: int = 5) -> list[dict]:
        """Semantic search over the agent's knowledge base."""
        return await self.memory.semantic.search(query, top_k)

    async def learn(self, text: str, metadata: dict | None = None) -> str:
        """Embed and store a document in semantic memory."""
        return await self.memory.semantic.store(text, metadata)

    # ── Step budget tracking ──────────────────────────────────────────────────

    def check_step_budget(self, current_step: int, max_steps: int) -> bool:
        """Returns True if within safe range; logs warning at 80% (§7.2)."""
        pct = current_step / max_steps * 100
        if pct >= 80:
            logger.warning(
                "[%s] step budget at %.0f%% (%d/%d)",
                self.ROLE, pct, current_step, max_steps,
            )
        return current_step < max_steps

    # ── Abstract interface ────────────────────────────────────────────────────

    @abstractmethod
    async def run(self, task: str, context: dict) -> dict:
        """
        Execute the agent's primary task.

        Args:
            task:    Human-readable task description
            context: Structured input data from the orchestrator

        Returns:
            Result dict with at minimum:
              {"status": "ok"|"error"|"hitl_blocked", "output": ...}
        """
        ...

    # ── String representation ─────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"role={self.ROLE!r}, "
            f"model={self.llm.model!r}, "
            f"backend={self.llm.mode!r})"
        )
