"""
ABWS Market Intelligence Agent — TC-007 compliance.

Researches niches, competitors, trends, and demand signals.
Scores confidence and triggers HITL-GEN if confidence < 0.70.
Web search via Brave Search free tier (2000 req/month) in Ollama mode.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any

import httpx

from .base import BaseAgent, CONFIDENCE_THRESHOLD
from ..core.hitl import GateID

logger = logging.getLogger("abws.market")


class MarketIntelligenceAgent(BaseAgent):

    ROLE = "market"
    SYSTEM_PROMPT = """You are the ABWS Market Intelligence Agent.
Your job is to research markets, niches, competitors, and demand signals to
identify high-value opportunities for micro-SaaS products, consulting engagements,
and content monetisation — especially in East African and emerging markets.

When given a research topic you must:
1. Identify the target market size and growth trajectory
2. List 3-5 key competitors with their pricing
3. Identify underserved segments or pain points
4. Estimate revenue potential (low / medium / high)
5. Assign a confidence score (0.0 – 1.0) based on data quality

Respond ONLY with a JSON object:
{
  "topic": "...",
  "market_size": "...",
  "growth_rate": "...",
  "competitors": [{"name": "...", "pricing": "...", "weakness": "..."}],
  "opportunities": ["...", "..."],
  "revenue_potential": "low|medium|high",
  "confidence": 0.0,
  "sources": ["..."],
  "summary": "..."
}"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._brave_key = os.getenv("BRAVE_SEARCH_API_KEY", "")

    async def run(self, task: str, context: dict) -> dict:
        topic = context.get("topic", task)

        async with self.span("research", meta={"topic": topic[:100]}):
            # 1. Gather web data if available
            web_snippets = await self._web_search(topic)

            # 2. Analyse with LLM
            analysis = await self._analyse(topic, web_snippets, context)

            # 3. Confidence gate
            confidence = analysis.get("confidence", 0.5)
            if confidence < CONFIDENCE_THRESHOLD:
                await self.confidence_gate(
                    confidence,
                    {"topic": topic, "analysis_summary": analysis.get("summary", "")},
                )

            # 4. Persist to memory
            await self.remember(
                "output",
                {"topic": topic, "analysis": analysis},
                tags=["market", "research"],
            )
            await self.learn(
                json.dumps(analysis),
                metadata={"topic": topic, "agent": self.ROLE},
            )

        return {
            "status": "ok",
            "output": analysis,
            "confidence": confidence,
        }

    async def _web_search(self, query: str) -> list[str]:
        """Brave Search free tier (2000 req/month). Graceful fallback if unavailable."""
        if not self._brave_key:
            logger.debug("no BRAVE_SEARCH_API_KEY — skipping web search")
            return []
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                r = await client.get(
                    "https://api.search.brave.com/res/v1/web/search",
                    headers={
                        "Accept": "application/json",
                        "Accept-Encoding": "gzip",
                        "X-Subscription-Token": self._brave_key,
                    },
                    params={"q": query, "count": 5},
                )
                r.raise_for_status()
                data = r.json()
                results = data.get("web", {}).get("results", [])
                snippets = [
                    f"{r.get('title', '')}: {r.get('description', '')}"
                    for r in results
                ]
                logger.info("web search returned %d results for '%s'", len(snippets), query)
                return snippets
        except Exception as exc:
            logger.warning("web search failed: %s", exc)
            return []

    async def _analyse(
        self, topic: str, web_snippets: list[str], context: dict
    ) -> dict:
        web_context = ""
        if web_snippets:
            web_context = "\n\nWeb search results:\n" + "\n".join(
                f"  {i+1}. {s}" for i, s in enumerate(web_snippets)
            )

        additional = ""
        if context.get("region"):
            additional += f"\nFocus on region: {context['region']}"
        if context.get("budget"):
            additional += f"\nTarget customer budget: {context['budget']}"

        messages = [{
            "role": "user",
            "content": (
                f"Research topic: {topic}"
                f"{web_context}"
                f"{additional}\n\n"
                "Return the JSON analysis object."
            ),
        }]

        resp = await self.infer(messages)

        try:
            raw = resp.text.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            return json.loads(raw.strip())
        except json.JSONDecodeError:
            # Extract what we can
            logger.warning("market analysis parse error; extracting partial data")
            return {
                "topic": topic,
                "summary": resp.text[:500],
                "confidence": 0.4,
                "sources": [],
                "revenue_potential": "unknown",
                "_parse_error": True,
            }

    # ── TC-007: confidence scoring test ───────────────────────────────────────

    @staticmethod
    def tc007_confidence_cases() -> list[dict]:
        """TC-007 test cases for confidence scoring behaviour."""
        return [
            {"confidence": 0.85, "expect_hitl": False, "label": "high confidence"},
            {"confidence": 0.70, "expect_hitl": False, "label": "at threshold"},
            {"confidence": 0.65, "expect_hitl": True,  "label": "below threshold"},
            {"confidence": 0.30, "expect_hitl": True,  "label": "very low confidence"},
        ]
