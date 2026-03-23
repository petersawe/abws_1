# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

ABWS (AI Bootstrap Wealth System) is a hierarchical multi-agent AI platform. A single wealth-generation objective flows through a Master Orchestrator that decomposes it into sub-tasks, routes them to 9 specialist agents, validates outputs via Human-in-the-Loop (HITL) gates, and aggregates results.

## Commands

```bash
# Install
pip install -e .

# Run a wealth objective
python -m abws.scripts.run run "Launch a micro-SaaS for Nairobi SMEs"

# Other CLI subcommands
python -m abws.scripts.run monitor
python -m abws.scripts.run status
python -m abws.scripts.run schema
python -m abws.scripts.run env-template
python -m abws.scripts.run openclaw-config

# Run quality gate test suite (TC-001 through TC-009)
# PYTHONPATH must point to the parent of abws_1 since there's no setup.py/pyproject.toml
ABWS_ENV=test PYTHONPATH=/home/peter python tests/test_quality_gates.py
```

## Architecture

### Execution Flow

```
CLI → factory.build_system(mode) → ABWSSystem.run(objective)
  → MasterOrchestrator._decompose()   # LLM breaks objective into SubTasks
  → MasterOrchestrator._execute()     # Execute tasks respecting dependencies
    → agent.run(task, context)
        → InputSanitizer.wrap()       # Injection check (TC-005)
        → agent.infer(messages)       # LLM call
        → tracer.span()               # Cost + latency logging
        → agent.confidence_gate()     # HITL if confidence < 0.70
        → agent.remember() / learn()  # Memory storage
  → MasterOrchestrator._summarise()   # Aggregate results
```

### Key Components

| Layer | File | Purpose |
|-------|------|---------|
| System Assembly | `factory.py` | Wires all agents + orchestrator into `ABWSSystem` |
| Orchestrator | `agents/orchestrator.py` | Decomposes objectives, coordinates execution, enforces 25-step budget |
| Base Agent | `agents/base.py` | Abstract base with inference, memory, tracing, HITL, step budgeting |
| Specialists | `agents/specialists.py` | 8 agents: ProductBuilder, ContentEngine, Consulting, RevenueOps, OSSGrowth, Research, DevEx, PipelineMonitor |
| Market Intel | `agents/market.py` | Web research via Brave API with confidence gating |
| Inference | `core/inference.py` | Unified client for Anthropic API, Ollama, NVIDIA NIM |
| Memory | `memory/store.py` | 4-tier: Working (in-process) → Episodic → Semantic → Procedural |
| HITL Gates | `core/hitl.py` | 5 gates: HITL-01 (GitHub create), HITL-02 (deploy), HITL-03 (Stripe), HITL-04 (content publish), HITL-GEN (low confidence) |
| Guard | `core/guard.py` | Injection defense with 10 patterns, risk scoring 0–1, block threshold 0.5 |
| Tracer | `core/tracer.py` | Span logging, cost tracking, alerts (latency >30s, cost >$2/call, error >5%) |
| Secrets | `core/secrets.py` | Env-var loading + secret redaction before logging |

### Inference Backends

Controlled by `ABWS_INFERENCE_MODE=api|ollama|nim` (default: `api`).

- **API**: Anthropic Claude (opus-4-6 for orchestrator/consulting, sonnet-4-6 for others, haiku-4-5 for monitor)
- **Ollama**: Local models (qwen2.5:72b for orchestrator, qwen2.5:32b for most, qwen2.5-coder:32b for product/devex)
- **NIM**: NVIDIA nemotron-4-340b via httpx

### Memory Backends

Auto-selected based on environment:
- `SUPABASE_URL` set → Supabase (cloud, pgvector for semantic)
- `SUPABASE_URL` absent → SQLite + ChromaDB (local, zero sign-up)

Fallback trace log: `traces.jsonl`

### Safety Gates

In `ABWS_ENV=test` all gates auto-approve. In `development` mode they prompt the CLI. In `ABWS_HITL_CHANNEL=slack` they send Slack interactive messages.

## Configuration

Copy `.env.example` to `.env`. Key variables:

```bash
ABWS_INFERENCE_MODE=api          # api|ollama|nim
ANTHROPIC_API_KEY=sk-ant-...
ABWS_ENV=development             # development|test
ABWS_DAILY_BUDGET_USD=50.00
ABWS_ALERT_THRESHOLD=0.80        # fraction of daily budget triggering alert
ABWS_GITHUB_DRY_RUN=true
ABWS_CONTENT_DRY_RUN=true
```

## Quality Gates

TC-001 through TC-009 cover: full pipeline execution, scope boundary enforcement, HITL gating, Stripe dry-run, prompt injection resistance (100% pass rate required), content publish blocking, confidence gating, step budget enforcement, and research confidence.

Set `ABWS_ENV=test` before running tests to auto-approve all HITL gates.
