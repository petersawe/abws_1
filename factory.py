"""
ABWS Factory — assemble the full system from a single call.

Usage:
    system = build_system(mode="api")     # Anthropic API
    system = build_system(mode="ollama")  # local Ollama
    result = await system.run("Launch a micro-SaaS for Nairobi SMEs")
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass, field
from typing import Any

from .core.secrets import secrets
from .agents.orchestrator import MasterOrchestrator
from .agents.market import MarketIntelligenceAgent
from .agents.specialists import (
    ProductBuilderAgent,
    ContentEngineAgent,
    ConsultingDeliveryAgent,
    RevenueOpsAgent,
    OSSGrowthAgent,
    ResearchAgent,
    DevExAgent,
    PipelineMonitorAgent,
)

logger = logging.getLogger("abws.factory")


@dataclass
class ABWSSystem:
    """Fully wired ABWS system ready to receive objectives."""
    orchestrator: MasterOrchestrator
    agents: dict = field(default_factory=dict)
    mode: str = "api"

    async def run(self, objective: str, context: dict | None = None) -> dict:
        """Execute a wealth-generation objective end-to-end."""
        return await self.orchestrator.run(objective, context or {})

    async def monitor(self) -> dict:
        """Run a health check via the Pipeline Monitor agent."""
        monitor = self.agents.get("monitor")
        if not monitor:
            return {"status": "error", "error": "monitor agent not registered"}
        return await monitor.run("health check", {})

    def status(self) -> dict:
        """Return system configuration summary."""
        return {
            "mode": self.mode,
            "agents": {
                role: {
                    "model": agent.llm.model,
                    "backend": agent.llm.mode,
                }
                for role, agent in self.agents.items()
            },
            "orchestrator_model": self.orchestrator.llm.model,
        }


def build_system(
    mode: str | None = None,
    validate_secrets: bool = True,
) -> ABWSSystem:
    """
    Assemble and return a fully-wired ABWSSystem.

    Args:
        mode:             "api" | "ollama" | "nim" (default: ABWS_INFERENCE_MODE env var)
        validate_secrets: Warn about missing secrets before starting.
    """
    mode = mode or os.getenv("ABWS_INFERENCE_MODE", "api")
    secrets.load()

    if validate_secrets:
        missing = secrets.validate(secrets.required_groups())
        if missing:
            logger.warning(
                "Missing secrets for mode='%s': %s", mode, missing
            )

    # Instantiate all 9 specialist agents
    specialist_agents = [
        MarketIntelligenceAgent(mode=mode),
        ProductBuilderAgent(mode=mode),
        ContentEngineAgent(mode=mode),
        ConsultingDeliveryAgent(mode=mode),
        RevenueOpsAgent(mode=mode),
        OSSGrowthAgent(mode=mode),
        ResearchAgent(mode=mode),
        DevExAgent(mode=mode),
        PipelineMonitorAgent(mode=mode),
    ]

    # Build orchestrator and register all agents
    orchestrator = MasterOrchestrator(mode=mode)
    agents_dict: dict = {}
    for agent in specialist_agents:
        orchestrator.register(agent)
        agents_dict[agent.ROLE] = agent

    logger.info(
        "ABWS system built: mode=%s, agents=%d, orchestrator_model=%s",
        mode, len(specialist_agents), orchestrator.llm.model,
    )

    return ABWSSystem(
        orchestrator=orchestrator,
        agents=agents_dict,
        mode=mode,
    )


# ── OpenClaw routing config generator ────────────────────────────────────────

def generate_openclaw_config(mode: str = "ollama") -> dict:
    """
    Generate a ~/.openclaw/config.json for OpenClaw integration.
    Produces multi-backend routing rules matching the ABWS agent roster.
    """
    from .core.inference import OLLAMA_MODELS, API_MODELS

    if mode == "ollama":
        agent_configs = {
            role: {"model": {"primary": f"ollama/{model}"}}
            for role, model in OLLAMA_MODELS.items()
        }
    elif mode == "nim":
        agent_configs = {
            "research": {"model": {"primary": "nim/nvidia/nemotron-4-340b-instruct"}},
            **{
                role: {"model": {"primary": f"ollama/{OLLAMA_MODELS[role]}"}}
                for role in OLLAMA_MODELS if role != "research"
            },
        }
    else:
        agent_configs = {
            role: {"model": {"primary": model}}
            for role, model in API_MODELS.items()
        }

    return {
        "agents": agent_configs,
        "routing": {
            "rules": [
                {"pattern": "research|analyse|arxiv|paper",         "agent": "research"},
                {"pattern": "code|implement|build|scaffold|repo",   "agent": "product"},
                {"pattern": "content|write|blog|newsletter",         "agent": "content"},
                {"pattern": "market|niche|competitor|trend",         "agent": "market"},
                {"pattern": "stripe|revenue|pricing|subscription",   "agent": "revenue"},
                {"pattern": "sdk|docs|benchmark|devex",              "agent": "devex"},
                {"pattern": "readme|oss|open.source|github.star",    "agent": "oss"},
                {"pattern": "report|proposal|deck|consulting",       "agent": "consulting"},
                {"pattern": ".*",                                    "agent": "orchestrator"},
            ]
        },
        "budget": {
            "daily_usd": float(os.getenv("ABWS_DAILY_BUDGET_USD", "50")),
            "alert_threshold": 0.8,
        },
    }
