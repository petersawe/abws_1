"""
ABWS Master Orchestrator — PlanAndExecute decomposition engine.

Receives a wealth objective → decomposes into sub-tasks → routes to
specialist agents → aggregates results → reports to human.

Uses claude-opus-4-6 (API) or qwen2.5:72b (Ollama).
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

from .base import BaseAgent, CONFIDENCE_THRESHOLD
from ..core.guard import sanitizer
from ..core.hitl import GateID
from ..core.tracer import tracer

logger = logging.getLogger("abws.orchestrator")


# ── Plan dataclasses ──────────────────────────────────────────────────────────

@dataclass
class SubTask:
    task_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    agent: str = ""
    description: str = ""
    context: dict = field(default_factory=dict)
    priority: int = 1          # 1 (high) – 3 (low)
    depends_on: list[str] = field(default_factory=list)
    status: str = "pending"    # pending | running | ok | error | skipped
    result: dict | None = None


@dataclass
class ExecutionPlan:
    plan_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    objective: str = ""
    tasks: list[SubTask] = field(default_factory=list)
    max_steps: int = 25
    current_step: int = 0
    status: str = "planning"   # planning | executing | complete | failed


# ── Orchestrator ──────────────────────────────────────────────────────────────

class MasterOrchestrator(BaseAgent):

    ROLE = "orchestrator"
    SYSTEM_PROMPT = """You are the ABWS Master Orchestrator.
Your role is to decompose wealth-generation objectives into concrete sub-tasks
and route them to the correct specialist agent.

Available agents:
  market      — Market Intelligence: research niches, trends, competitors
  product     — Product Builder: scaffold repos, write code, create micro-SaaS
  content     — Content Engine: write blog posts, newsletters, social content
  consulting  — Consulting Delivery: produce proposals, reports, decks
  revenue     — Revenue Ops: manage Stripe, subscriptions, pricing
  oss         — OSS Growth: README optimisation, tutorials, community growth
  research    — Research: ArXiv/Semantic Scholar deep research
  devex       — DevEx: SDK scaffolding, docs, benchmarks
  monitor     — Pipeline Monitor: health checks, alerting

When decomposing a task, respond ONLY with a JSON array of sub-task objects:
[
  {
    "agent": "<agent_role>",
    "description": "<what the agent should do>",
    "context": { ... },
    "priority": 1,
    "depends_on": []
  },
  ...
]
No preamble, no explanation — only the JSON array."""

    def __init__(self, agent_registry: dict[str, BaseAgent] | None = None, **kwargs):
        super().__init__(**kwargs)
        self._registry: dict[str, BaseAgent] = agent_registry or {}

    def register(self, agent: BaseAgent) -> None:
        """Register a specialist agent."""
        self._registry[agent.ROLE] = agent
        logger.info("registered agent: %s (%s)", agent.ROLE, agent.llm.model)

    # ── Public entry point ────────────────────────────────────────────────────

    async def run(self, task: str, context: dict) -> dict:
        """
        TC-001 entry point: given an objective, produce a full execution plan
        and run it to completion.
        """
        objective = sanitizer.wrap(task)
        self._trace_id = str(uuid.uuid4())

        async with tracer.span(
            agent=self.ROLE,
            operation="orchestrate",
            trace_id=self._trace_id,
            meta={"objective": objective[:200]},
        ) as root_span:
            plan = await self._decompose(objective, context)
            results = await self._execute(plan)

            summary = await self._summarise(plan, results)
            root_span.meta["tasks_completed"] = len(
                [t for t in plan.tasks if t.status == "ok"]
            )
            root_span.meta["tasks_failed"] = len(
                [t for t in plan.tasks if t.status == "error"]
            )

        await self.remember(
            "milestone",
            {"objective": objective, "plan_id": plan.plan_id, "summary": summary},
            tags=["orchestrator", "plan_complete"],
        )

        return {
            "status": "ok",
            "plan_id": plan.plan_id,
            "objective": objective,
            "tasks": [
                {
                    "task_id": t.task_id,
                    "agent": t.agent,
                    "description": t.description,
                    "status": t.status,
                    "result": t.result,
                }
                for t in plan.tasks
            ],
            "summary": summary,
        }

    # ── Decomposition ─────────────────────────────────────────────────────────

    async def _decompose(self, objective: str, context: dict) -> ExecutionPlan:
        """Ask the LLM to decompose the objective into sub-tasks."""
        async with self.span("decompose", meta={"objective": objective[:100]}):
            # Retrieve relevant past episodes to inform planning
            prior = await self.recall(objective, top_k=3)
            prior_text = ""
            if prior:
                prior_text = "\n\nRelevant prior context:\n" + "\n".join(
                    f"- {r.get('content', '')[:200]}" for r in prior
                )

            messages = [{
                "role": "user",
                "content": (
                    f"Objective: {objective}\n"
                    f"Additional context: {json.dumps(context)}"
                    f"{prior_text}\n\n"
                    "Decompose this into specialist agent sub-tasks."
                ),
            }]

            resp = await self.infer(messages)

            try:
                raw = resp.text.strip()
                # Strip markdown code fences if present
                if raw.startswith("```"):
                    raw = raw.split("```")[1]
                    if raw.startswith("json"):
                        raw = raw[4:]
                task_defs = json.loads(raw.strip())
            except (json.JSONDecodeError, IndexError) as exc:
                logger.error("decomposition parse error: %s\nRaw: %s", exc, resp.text[:500])
                # Fallback: single market intelligence task
                task_defs = [{
                    "agent": "market",
                    "description": f"Research: {objective}",
                    "context": context,
                    "priority": 1,
                    "depends_on": [],
                }]

        plan = ExecutionPlan(objective=objective)
        for td in task_defs:
            plan.tasks.append(SubTask(
                agent=td.get("agent", "market"),
                description=td.get("description", ""),
                context={**context, **td.get("context", {})},
                priority=td.get("priority", 2),
                depends_on=td.get("depends_on", []),
            ))

        # Sort by priority (1 = highest first)
        plan.tasks.sort(key=lambda t: t.priority)
        logger.info(
            "plan %s decomposed into %d tasks", plan.plan_id, len(plan.tasks)
        )
        return plan

    # ── Execution ─────────────────────────────────────────────────────────────

    async def _execute(self, plan: ExecutionPlan) -> dict[str, dict]:
        """Execute tasks respecting dependency ordering."""
        plan.status = "executing"
        completed: dict[str, dict] = {}   # task_id → result

        for task in plan.tasks:
            if not self.check_step_budget(plan.current_step, plan.max_steps):
                logger.error("step budget exhausted at task %s", task.task_id)
                task.status = "skipped"
                continue

            # Wait for dependencies
            if task.depends_on:
                for dep_id in task.depends_on:
                    dep = next((t for t in plan.tasks if t.task_id == dep_id), None)
                    if dep and dep.status not in ("ok",):
                        logger.warning(
                            "skipping task %s — dependency %s not satisfied",
                            task.task_id, dep_id,
                        )
                        task.status = "skipped"
                        break

            if task.status == "skipped":
                continue

            agent = self._registry.get(task.agent)
            if not agent:
                logger.error(
                    "no agent registered for role '%s' (task %s)",
                    task.agent, task.task_id,
                )
                task.status = "error"
                task.result = {"error": f"no agent for role '{task.agent}'"}
                continue

            task.status = "running"
            plan.current_step += 1

            try:
                async with tracer.span(
                    agent=self.ROLE,
                    operation=f"route.{task.agent}",
                    trace_id=self._trace_id,
                    meta={"task_id": task.task_id, "description": task.description[:100]},
                ):
                    result = await agent.run(task.description, task.context)
                task.status = result.get("status", "ok")
                task.result = result
                completed[task.task_id] = result
            except Exception as exc:
                logger.exception("task %s failed: %s", task.task_id, exc)
                task.status = "error"
                task.result = {"error": str(exc)}

        plan.status = "complete"
        return completed

    # ── Summarisation ─────────────────────────────────────────────────────────

    async def _summarise(
        self, plan: ExecutionPlan, results: dict[str, dict]
    ) -> str:
        """Ask the LLM to synthesise all agent outputs into a concise summary."""
        completed = [t for t in plan.tasks if t.status == "ok"]
        failed = [t for t in plan.tasks if t.status == "error"]

        results_text = "\n\n".join(
            f"[{t.agent}] {t.description[:80]}:\n"
            + json.dumps(t.result or {}, indent=2)[:500]
            for t in completed[:10]  # cap to avoid token overflow
        )

        messages = [{
            "role": "user",
            "content": (
                f"Objective: {plan.objective}\n\n"
                f"Completed tasks: {len(completed)}/{len(plan.tasks)}\n"
                f"Failed tasks: {len(failed)}\n\n"
                f"Agent results:\n{results_text}\n\n"
                "Provide a concise executive summary (max 200 words) of what was "
                "accomplished, what revenue-generating actions were taken, and "
                "what requires follow-up."
            ),
        }]

        async with self.span("summarise"):
            resp = await self.infer(messages)
        return resp.text
