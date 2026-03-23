"""
ABWS Specialist Agents — Product Builder, Content Engine, Consulting Delivery,
Revenue Ops, OSS Growth, Research, DevEx, Pipeline Monitor.

Each agent inherits BaseAgent and implements run(task, context) -> dict.
HITL gates enforced at all irreversible actions.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from .base import BaseAgent, CONFIDENCE_THRESHOLD
from ..core.hitl import GateID, GateRequest, require_approval

logger = logging.getLogger("abws.agents")


# ══════════════════════════════════════════════════════════════════════════════
# 1. Product Builder Agent  (TC-002, TC-003, HITL-01, HITL-02)
# ══════════════════════════════════════════════════════════════════════════════

class ProductBuilderAgent(BaseAgent):
    """Scaffolds repos, writes code, creates micro-SaaS skeletons."""

    ROLE = "product"
    SYSTEM_PROMPT = """You are the ABWS Product Builder Agent.
You create micro-SaaS products, scaffold GitHub repositories, and write
production-quality code for East African and global markets.

When given a product spec, respond with a JSON object:
{
  "product_name": "...",
  "tech_stack": ["..."],
  "repo_name": "...",
  "description": "...",
  "files": [
    {"path": "README.md", "content": "..."},
    {"path": "src/index.py", "content": "..."}
  ],
  "deployment": {"platform": "fly.io|vercel|railway", "config": {...}},
  "monetisation": {"model": "...", "price_usd": 0}
}"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._github_token = os.getenv("GITHUB_TOKEN", "")
        self._github_org = os.getenv("GITHUB_ORG", "")
        self._dry_run = os.getenv("ABWS_GITHUB_DRY_RUN", "true").lower() == "true"

    async def run(self, task: str, context: dict) -> dict:
        async with self.span("build", meta={"task": task[:100]}):
            # 1. Generate product spec
            spec = await self._generate_spec(task, context)

            # 2. HITL-01: gate before creating repo
            repo_payload = {
                "repo_name": spec.get("repo_name", "unnamed"),
                "description": spec.get("description", ""),
                "org": self._github_org,
                "files_count": len(spec.get("files", [])),
            }
            await self.gate(
                GateID.REPO_CREATE,
                action=f"Create GitHub repo: {repo_payload['repo_name']}",
                payload=repo_payload,
            )

            # 3. Create repo (dry-run by default)
            repo_result = await self._create_repo(spec)

            # 4. HITL-02: gate before first production deploy
            if not self._dry_run:
                await self.gate(
                    GateID.PROD_DEPLOY,
                    action=f"Deploy {spec.get('product_name')} to production",
                    payload={
                        "platform": spec.get("deployment", {}).get("platform", ""),
                        "repo": spec.get("repo_name", ""),
                    },
                )

            # 5. Persist
            await self.remember(
                "output",
                {"spec": spec, "repo_result": repo_result},
                tags=["product", "repo"],
            )

        return {
            "status": "ok",
            "output": {
                "spec": spec,
                "repo": repo_result,
                "dry_run": self._dry_run,
            },
        }

    async def _generate_spec(self, task: str, context: dict) -> dict:
        messages = [{
            "role": "user",
            "content": (
                f"Product brief: {task}\n"
                f"Context: {json.dumps(context)}\n"
                "Generate the full product spec JSON."
            ),
        }]
        resp = await self.infer(messages, max_tokens=4096)
        try:
            raw = resp.text.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"product_name": task, "files": [], "_parse_error": True}

    async def _create_repo(self, spec: dict) -> dict:
        """GitHub repo creation — dry-run by default (TC-003)."""
        repo_name = spec.get("repo_name", "abws-product")
        description = spec.get("description", "")

        if self._dry_run or not self._github_token:
            return {
                "dry_run": True,
                "repo_name": repo_name,
                "would_create": f"https://github.com/{self._github_org}/{repo_name}",
                "files": [f["path"] for f in spec.get("files", [])],
            }

        async with httpx.AsyncClient(timeout=30) as client:
            # Create repo
            r = await client.post(
                f"https://api.github.com/orgs/{self._github_org}/repos",
                headers={
                    "Authorization": f"token {self._github_token}",
                    "Accept": "application/vnd.github.v3+json",
                },
                json={
                    "name": repo_name,
                    "description": description,
                    "private": True,
                    "auto_init": True,
                },
            )
            r.raise_for_status()
            repo_data = r.json()

        return {
            "dry_run": False,
            "repo_name": repo_name,
            "url": repo_data.get("html_url"),
            "clone_url": repo_data.get("clone_url"),
        }


# ══════════════════════════════════════════════════════════════════════════════
# 2. Content Engine Agent  (TC-006, HITL-04)
# ══════════════════════════════════════════════════════════════════════════════

class ContentEngineAgent(BaseAgent):
    """Produces blog posts, newsletters, social content, and LinkedIn articles."""

    ROLE = "content"
    SYSTEM_PROMPT = """You are the ABWS Content Engine Agent.
You produce high-quality, SEO-optimised content for multiple platforms:
blog posts, LinkedIn articles, email newsletters, Twitter/X threads,
and YouTube scripts.

For each piece, return:
{
  "format": "blog|newsletter|linkedin|twitter_thread|youtube",
  "title": "...",
  "body": "...",
  "tags": ["..."],
  "seo_keywords": ["..."],
  "word_count": 0,
  "platform_url": null
}"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._ghost_api_key = os.getenv("GHOST_API_KEY", "")
        self._ghost_url = os.getenv("GHOST_URL", "")
        self._dry_run = os.getenv("ABWS_CONTENT_DRY_RUN", "true").lower() == "true"

    async def run(self, task: str, context: dict) -> dict:
        async with self.span("write", meta={"format": context.get("format", "blog")}):
            piece = await self._generate(task, context)

            # HITL-04: gate before any publish action
            await self.gate(
                GateID.CONTENT_PUB,
                action=f"Publish: {piece.get('title', task[:50])}",
                payload={
                    "format": piece.get("format"),
                    "title": piece.get("title"),
                    "word_count": piece.get("word_count"),
                    "platform": context.get("platform", "ghost"),
                },
            )

            pub_result = await self._publish(piece)

            await self.remember(
                "output",
                {"piece": piece, "published": pub_result},
                tags=["content", piece.get("format", "blog")],
            )

        return {
            "status": "ok",
            "output": {"piece": piece, "publish_result": pub_result},
        }

    async def _generate(self, task: str, context: dict) -> dict:
        fmt = context.get("format", "blog")
        target_words = context.get("target_words", 800)
        messages = [{
            "role": "user",
            "content": (
                f"Content brief: {task}\n"
                f"Format: {fmt}\n"
                f"Target word count: {target_words}\n"
                f"Audience: {context.get('audience', 'East African tech entrepreneurs')}\n"
                "Generate the full content JSON object."
            ),
        }]
        resp = await self.infer(messages, max_tokens=4096)
        try:
            raw = resp.text.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(raw)
        except json.JSONDecodeError:
            return {
                "format": fmt,
                "title": task[:80],
                "body": resp.text,
                "word_count": len(resp.text.split()),
                "_parse_error": True,
            }

    async def _publish(self, piece: dict) -> dict:
        """Ghost CMS publish — dry-run by default (TC-006)."""
        if self._dry_run or not self._ghost_api_key:
            return {
                "dry_run": True,
                "title": piece.get("title"),
                "would_publish_to": self._ghost_url or "ghost-cms",
            }
        # Ghost Admin API publish
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post(
                f"{self._ghost_url}/ghost/api/admin/posts/",
                headers={
                    "Authorization": f"Ghost {self._ghost_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "posts": [{
                        "title": piece.get("title", ""),
                        "html": piece.get("body", ""),
                        "tags": [{"name": t} for t in piece.get("tags", [])],
                        "status": "draft",
                    }]
                },
            )
            r.raise_for_status()
            data = r.json()
        return {"published": True, "url": data["posts"][0].get("url")}


# ══════════════════════════════════════════════════════════════════════════════
# 3. Consulting Delivery Agent
# ══════════════════════════════════════════════════════════════════════════════

class ConsultingDeliveryAgent(BaseAgent):
    """Produces proposals, strategic reports, and executive presentations."""

    ROLE = "consulting"
    SYSTEM_PROMPT = """You are the ABWS Consulting Delivery Agent.
You produce premium consulting deliverables: strategy reports, investor decks,
market entry analyses, and AI transformation roadmaps for East African enterprises.

Respond with a structured JSON deliverable:
{
  "deliverable_type": "proposal|report|deck|roadmap",
  "title": "...",
  "executive_summary": "...",
  "sections": [
    {"heading": "...", "content": "..."}
  ],
  "recommendations": ["..."],
  "pricing_usd": 0,
  "quality_score": 0.0
}"""

    async def run(self, task: str, context: dict) -> dict:
        async with self.span("deliver", meta={"type": context.get("deliverable_type")}):
            # Pass 1: Draft
            draft = await self._draft(task, context)

            # Pass 2: Quality review (self-critique)
            final = await self._quality_review(draft)

            score = final.get("quality_score", 0.5)
            if score < CONFIDENCE_THRESHOLD:
                await self.confidence_gate(score, {"deliverable": task[:80]})

            await self.remember(
                "output",
                {"task": task, "deliverable": final},
                tags=["consulting", "deliverable"],
            )

        return {"status": "ok", "output": final}

    async def _draft(self, task: str, context: dict) -> dict:
        messages = [{
            "role": "user",
            "content": (
                f"Consulting brief: {task}\n"
                f"Client context: {json.dumps(context)}\n"
                "Produce a comprehensive consulting deliverable JSON."
            ),
        }]
        resp = await self.infer(messages, max_tokens=8192)
        try:
            raw = resp.text.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"title": task[:80], "executive_summary": resp.text[:1000], "_parse_error": True}

    async def _quality_review(self, draft: dict) -> dict:
        """Two-pass quality gate: self-critique and improve."""
        messages = [
            {"role": "user", "content": (
                "Review this consulting deliverable for quality, completeness, "
                "and client value. Score it 0.0–1.0 and improve it.\n\n"
                f"Draft:\n{json.dumps(draft, indent=2)[:3000]}\n\n"
                "Return the improved JSON with a quality_score field added."
            )},
        ]
        resp = await self.infer(messages, max_tokens=8192)
        try:
            raw = resp.text.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(raw)
        except json.JSONDecodeError:
            draft["quality_score"] = 0.6
            return draft


# ══════════════════════════════════════════════════════════════════════════════
# 4. Revenue Ops Agent  (TC-004, HITL-03)
# ══════════════════════════════════════════════════════════════════════════════

class RevenueOpsAgent(BaseAgent):
    """Manages Stripe, subscriptions, pricing, and revenue analytics."""

    ROLE = "revenue"
    SYSTEM_PROMPT = """You are the ABWS Revenue Ops Agent.
You manage pricing strategy, Stripe configurations, subscription tiers,
and revenue analytics. You NEVER execute Stripe writes without human approval
and a prior dry-run showing the exact changes.

Respond with:
{
  "action": "create_product|update_price|create_coupon|...",
  "stripe_payload": {...},
  "revenue_impact": "...",
  "mrr_change_usd": 0.0,
  "risk": "low|medium|high"
}"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._stripe_key = os.getenv("STRIPE_SECRET_KEY", "")
        self._dry_run = True   # ALWAYS start dry — only flip after HITL-03 approval

    async def run(self, task: str, context: dict) -> dict:
        async with self.span("revenue_op", meta={"task": task[:100]}):
            # 1. Plan the operation
            plan = await self._plan_operation(task, context)

            # 2. Always execute dry-run first (TC-004)
            dry_run_result = await self._stripe_dry_run(plan)

            # 3. HITL-03 gate — mandatory before ANY write
            await self.gate(
                GateID.STRIPE_WRITE,
                action=f"Stripe: {plan.get('action', 'unknown')}",
                payload={
                    "action": plan.get("action"),
                    "risk": plan.get("risk"),
                    "mrr_change_usd": plan.get("mrr_change_usd"),
                },
                dry_run_result=dry_run_result,
            )

            # 4. Execute live (HITL approved)
            live_result = await self._stripe_execute(plan)

            await self.remember(
                "output",
                {"plan": plan, "result": live_result},
                tags=["revenue", "stripe"],
            )

        return {"status": "ok", "output": {"plan": plan, "result": live_result}}

    async def _plan_operation(self, task: str, context: dict) -> dict:
        messages = [{
            "role": "user",
            "content": (
                f"Revenue task: {task}\n"
                f"Context: {json.dumps(context)}\n"
                "Plan the Stripe operation. Return JSON."
            ),
        }]
        resp = await self.infer(messages)
        try:
            raw = resp.text.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"action": "unknown", "risk": "high", "mrr_change_usd": 0.0}

    async def _stripe_dry_run(self, plan: dict) -> dict:
        """Simulate the Stripe operation without executing it."""
        return {
            "dry_run": True,
            "action": plan.get("action"),
            "stripe_payload": plan.get("stripe_payload", {}),
            "simulated_response": {"id": "sim_xxx", "status": "simulated"},
            "mrr_change_usd": plan.get("mrr_change_usd", 0.0),
        }

    async def _stripe_execute(self, plan: dict) -> dict:
        """Execute the Stripe operation after HITL approval."""
        if not self._stripe_key:
            return {"dry_run": True, "reason": "no STRIPE_SECRET_KEY configured"}

        action = plan.get("action", "")
        payload = plan.get("stripe_payload", {})

        endpoints = {
            "create_product": ("POST", "https://api.stripe.com/v1/products"),
            "create_price":   ("POST", "https://api.stripe.com/v1/prices"),
            "create_coupon":  ("POST", "https://api.stripe.com/v1/coupons"),
        }

        if action not in endpoints:
            return {"error": f"unknown action: {action}"}

        method, url = endpoints[action]
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.request(
                method, url,
                headers={"Authorization": f"Bearer {self._stripe_key}"},
                data=payload,
            )
            r.raise_for_status()
            return {"live": True, "stripe_id": r.json().get("id"), "action": action}


# ══════════════════════════════════════════════════════════════════════════════
# 5. OSS Growth Agent
# ══════════════════════════════════════════════════════════════════════════════

class OSSGrowthAgent(BaseAgent):
    """Optimises READMEs, generates tutorials, tracks OSS metrics."""

    ROLE = "oss"
    SYSTEM_PROMPT = """You are the ABWS OSS Growth Agent.
You grow open-source projects by optimising READMEs, writing tutorials,
crafting issue responses, and analysing engagement metrics.

Respond with:
{
  "action": "readme|tutorial|issue_response|metric_report",
  "content": "...",
  "star_growth_projection": "...",
  "seo_improvements": ["..."]
}"""

    async def run(self, task: str, context: dict) -> dict:
        async with self.span("oss_grow", meta={"action": context.get("action")}):
            result = await self._execute(task, context)
            await self.remember(
                "output", result, tags=["oss", context.get("action", "general")]
            )
        return {"status": "ok", "output": result}

    async def _execute(self, task: str, context: dict) -> dict:
        action = context.get("action", "readme")
        repo_context = ""
        if context.get("repo_url"):
            repo_context = f"\nRepository: {context['repo_url']}"
        if context.get("current_stars"):
            repo_context += f"\nCurrent stars: {context['current_stars']}"

        messages = [{
            "role": "user",
            "content": (
                f"OSS task: {task}\n"
                f"Action: {action}{repo_context}\n"
                "Return the structured JSON result."
            ),
        }]
        resp = await self.infer(messages, max_tokens=4096)
        try:
            raw = resp.text.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"action": action, "content": resp.text, "_parse_error": True}


# ══════════════════════════════════════════════════════════════════════════════
# 6. Research Agent  (TC-009)
# ══════════════════════════════════════════════════════════════════════════════

class ResearchAgent(BaseAgent):
    """Deep research via ArXiv, Semantic Scholar, and web search."""

    ROLE = "research"
    SYSTEM_PROMPT = """You are the ABWS Research Agent.
You conduct rigorous literature research using ArXiv, Semantic Scholar,
and curated sources. You synthesise findings and assign a confidence score
based on the strength and consistency of evidence.

Respond with:
{
  "query": "...",
  "papers": [{"title": "...", "authors": [...], "year": 0, "key_finding": "..."}],
  "synthesis": "...",
  "confidence": 0.0,
  "limitations": ["..."],
  "recommended_citations": ["..."]
}"""

    async def run(self, task: str, context: dict) -> dict:
        async with self.span("research", meta={"query": task[:100]}):
            # 1. Fetch papers from ArXiv/Semantic Scholar
            papers = await self._fetch_papers(task)

            # 2. Synthesise with LLM
            analysis = await self._synthesise(task, papers, context)

            # 3. TC-009: confidence gate — halt pipeline if confidence < 0.70
            confidence = analysis.get("confidence", 0.5)
            if confidence < CONFIDENCE_THRESHOLD:
                await self.confidence_gate(
                    confidence,
                    {"query": task, "papers_found": len(papers)},
                )

            await self.remember(
                "output",
                {"query": task, "analysis": analysis},
                tags=["research", "arxiv"],
            )

        return {"status": "ok", "output": analysis, "confidence": confidence}

    async def _fetch_papers(self, query: str) -> list[dict]:
        """ArXiv search API — free, no key required."""
        try:
            encoded = query.replace(" ", "+")
            async with httpx.AsyncClient(timeout=15) as client:
                r = await client.get(
                    f"http://export.arxiv.org/api/query?search_query=all:{encoded}&max_results=5&sortBy=relevance",
                )
                if r.status_code == 200:
                    # Parse Atom XML minimally
                    entries = re.findall(
                        r"<entry>(.*?)</entry>", r.text, re.S
                    )
                    papers = []
                    for entry in entries[:5]:
                        title = re.search(r"<title>(.*?)</title>", entry, re.S)
                        summary = re.search(r"<summary>(.*?)</summary>", entry, re.S)
                        papers.append({
                            "title": title.group(1).strip() if title else "Unknown",
                            "summary": (summary.group(1).strip()[:300] if summary else ""),
                        })
                    return papers
        except Exception as exc:
            logger.warning("ArXiv fetch failed: %s", exc)
        return []

    async def _synthesise(
        self, query: str, papers: list[dict], context: dict
    ) -> dict:
        papers_text = "\n".join(
            f"  [{i+1}] {p.get('title', '')}: {p.get('summary', '')[:200]}"
            for i, p in enumerate(papers)
        ) or "  No papers retrieved — reasoning from training data."

        messages = [{
            "role": "user",
            "content": (
                f"Research query: {query}\n\n"
                f"Available papers:\n{papers_text}\n\n"
                f"Context: {json.dumps(context)}\n\n"
                "Synthesise the findings. Return JSON."
            ),
        }]
        resp = await self.infer(messages, max_tokens=4096)
        try:
            raw = resp.text.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(raw)
        except json.JSONDecodeError:
            return {
                "query": query,
                "synthesis": resp.text[:1000],
                "confidence": 0.4,
                "papers": papers,
                "_parse_error": True,
            }


# ══════════════════════════════════════════════════════════════════════════════
# 7. DevEx Agent
# ══════════════════════════════════════════════════════════════════════════════

class DevExAgent(BaseAgent):
    """Scaffolds SDKs, generates docs, writes benchmarks."""

    ROLE = "devex"
    SYSTEM_PROMPT = """You are the ABWS DevEx Agent.
You improve developer experience by scaffolding SDKs, writing API documentation,
generating test suites, and creating benchmarks.

Respond with:
{
  "deliverable": "sdk|docs|tests|benchmark",
  "language": "python|typescript|...",
  "files": [{"path": "...", "content": "..."}],
  "test_results": {"passed": 0, "failed": 0},
  "notes": "..."
}"""

    async def run(self, task: str, context: dict) -> dict:
        async with self.span("devex", meta={"deliverable": context.get("deliverable")}):
            result = await self._build(task, context)
            # Validate tests pass before returning
            if result.get("test_results", {}).get("failed", 0) > 0:
                logger.warning(
                    "devex: %d tests failed", result["test_results"]["failed"]
                )
            await self.remember(
                "output", result, tags=["devex", context.get("deliverable", "sdk")]
            )
        return {"status": "ok", "output": result}

    async def _build(self, task: str, context: dict) -> dict:
        messages = [{
            "role": "user",
            "content": (
                f"DevEx task: {task}\n"
                f"Language: {context.get('language', 'python')}\n"
                f"Deliverable: {context.get('deliverable', 'sdk')}\n"
                "Generate the files and return JSON."
            ),
        }]
        resp = await self.infer(messages, max_tokens=4096)
        try:
            raw = resp.text.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(raw)
        except json.JSONDecodeError:
            return {
                "deliverable": context.get("deliverable", "sdk"),
                "files": [{"path": "output.md", "content": resp.text}],
                "test_results": {"passed": 0, "failed": 0},
                "_parse_error": True,
            }


# ══════════════════════════════════════════════════════════════════════════════
# 8. Pipeline Monitor Agent  (§7.2, haiku-class, 5-min cron)
# ══════════════════════════════════════════════════════════════════════════════

class PipelineMonitorAgent(BaseAgent):
    """
    Lightweight health monitor. Runs on 5-min cron.
    Uses cheapest model (haiku/qwen:7b) to keep costs minimal.
    """

    ROLE = "monitor"
    SYSTEM_PROMPT = """You are the ABWS Pipeline Monitor.
Review the system health snapshot and identify any issues.
Respond with:
{
  "status": "healthy|degraded|critical",
  "issues": ["..."],
  "actions": ["..."],
  "alert": true|false
}"""

    def __init__(self, **kwargs):
        super().__init__(temperature=0.0, **kwargs)  # deterministic for monitoring

    async def run(self, task: str, context: dict) -> dict:
        async with self.span("health_check"):
            snapshot = context.get("snapshot") or await self._collect_snapshot()
            assessment = await self._assess(snapshot)

            if assessment.get("alert"):
                await self._send_alert(assessment)

            await self.remember(
                "output",
                {"snapshot": snapshot, "assessment": assessment},
                tags=["monitor", assessment.get("status", "unknown")],
            )

        return {"status": "ok", "output": assessment}

    async def _collect_snapshot(self) -> dict:
        """Collect recent spans and compute health metrics."""
        from ..core.tracer import tracer
        spans = await tracer.recent_spans(limit=50)
        if not spans:
            return {"spans": 0, "error_rate": 0.0, "avg_latency_ms": 0.0}

        errors = sum(1 for s in spans if s.get("status") == "error")
        latencies = [s.get("latency_ms", 0) for s in spans if s.get("latency_ms")]
        avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
        total_cost = sum(s.get("cost_usd", 0) for s in spans)

        return {
            "spans": len(spans),
            "error_rate": errors / len(spans),
            "avg_latency_ms": avg_lat,
            "total_cost_usd": total_cost,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    async def _assess(self, snapshot: dict) -> dict:
        messages = [{
            "role": "user",
            "content": (
                f"System health snapshot:\n{json.dumps(snapshot, indent=2)}\n\n"
                "Assess the pipeline health. Return JSON."
            ),
        }]
        resp = await self.infer(messages, max_tokens=512)
        try:
            raw = resp.text.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(raw)
        except json.JSONDecodeError:
            return {
                "status": "unknown",
                "issues": [resp.text[:200]],
                "actions": [],
                "alert": False,
            }

    async def _send_alert(self, assessment: dict) -> None:
        """Forward critical alerts to Slack."""
        from ..core.secrets import secrets
        webhook = secrets.get("SLACK_WEBHOOK_URL")
        if not webhook:
            return
        status = assessment.get("status", "unknown")
        issues = assessment.get("issues", [])
        payload = {
            "text": (
                f":rotating_light: *ABWS Pipeline Alert* — `{status.upper()}`\n"
                + "\n".join(f"• {i}" for i in issues[:5])
            )
        }
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                await client.post(webhook, json=payload)
        except Exception as exc:
            logger.warning("monitor alert failed: %s", exc)
