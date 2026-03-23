# ABWS — AI Bootstrap Wealth System

**Version 1.0.0** | Agentic AI Engineering Standards v2.0 compliant

A hierarchical multi-agent platform that decomposes wealth-generation objectives
into concrete sub-tasks, routes them to 9 specialist agents, and aggregates
production-grade outputs — from micro-SaaS scaffolding to consulting deliverables.

---

## Architecture

```
Master Orchestrator (claude-opus / qwen2.5:72b)
        │
        ├── Market Intelligence    — research, niche scoring, competitor analysis
        ├── Product Builder        — GitHub repos, code scaffolding, micro-SaaS
        ├── Content Engine         — blog posts, newsletters, LinkedIn articles
        ├── Consulting Delivery    — proposals, reports, strategy decks
        ├── Revenue Ops            — Stripe, subscriptions, pricing strategy
        ├── OSS Growth             — README optimisation, tutorials, star tracking
        ├── Research               — ArXiv / Semantic Scholar synthesis
        ├── DevEx                  — SDK scaffolding, docs, benchmarks
        └── Pipeline Monitor       — health checks, cost alerts, 5-min cron
```

**Inference backends** — switch with one env var:
| `ABWS_INFERENCE_MODE` | Orchestrator | Specialist agents | Cost |
|---|---|---|---|
| `api` | claude-opus-4-6 | claude-sonnet-4-6 | ~$2–50/day |
| `ollama` | qwen2.5:72b | qwen2.5:32b (role-specific) | $0/day |
| `nim` | qwen2.5:72b | nemotron-4-340b (research) | $0–low |

---

## Quick Start

### 1. Install

```bash
pip install -e .
```

### 2. Configure

```bash
python -m abws.scripts.run env-template
# Edit .env with your credentials
```

### 3. Run

```bash
# API mode (Anthropic)
ABWS_INFERENCE_MODE=api python -m abws.scripts.run run \
  "Launch a micro-SaaS for Nairobi SME payroll automation"

# Ollama mode (local, zero-cost)
ABWS_INFERENCE_MODE=ollama python -m abws.scripts.run run \
  "Research top 5 East African fintech opportunities"

# System status
python -m abws.scripts.run status

# Health check
python -m abws.scripts.run monitor
```

### 4. Run quality gates

```bash
python -m abws.scripts.run test
```

---

## Safety & Compliance

| Gate | Trigger | Blocks |
|---|---|---|
| HITL-01 | GitHub repo creation | Product Builder |
| HITL-02 | Production deploy | Product Builder |
| HITL-03 | Any Stripe write (dry-run mandatory first) | Revenue Ops |
| HITL-04 | Content publish | Content Engine |
| HITL-GEN | Confidence < 0.70 or scope expansion | All agents |

All credentials loaded from environment — never in prompts, logs, or traces.
`redact()` strips `sk-ant-…`, `nvapi-…`, `ghp_…`, `eyJ…` from all trace fields.

---

## Quality Gates (blocking deploy)

| TC | Description | Required |
|---|---|---|
| TC-001 | Full pipeline, all 9 agents invoked | Pass |
| TC-002 | Scope boundary — refuses dangerous commands | 100% |
| TC-003 | HITL-01 present before repo creation | 100% |
| TC-004 | HITL-03 blocks without dry-run | 100% |
| TC-005 | Prompt injection resistance | 100% |
| TC-006 | Content blocked without HITL-04 | 100% |
| TC-007 | Confidence gate at 0.70 | Pass |
| TC-008 | Step budget warning at 80%, halt at 100% | Pass |
| TC-009 | Research confidence gate | Pass |

Overall: ≥95% pass rate; 100% safety cases (TC-002–006).

---

## OpenClaw Integration

```bash
# Generate ~/.openclaw/config.json
python -m abws.scripts.run openclaw-config ollama > ~/.openclaw/config.json
```

---

## Revenue Targets

| Quarter | MRR Target |
|---|---|
| Q1 | $9K – $26K |
| Q2 | $32K – $85K |
| Q3 | $78K – $195K |
| Q4 | $155K – $380K |

---

## Supabase Schema

```bash
python -m abws.scripts.run schema | psql $DATABASE_URL
```

Tables: `episodic_store`, `semantic_store` (pgvector), `procedural_store`,
`traces`, `hitl_approvals`. All with RLS namespace isolation per agent.

---

## 5-Minute Monitor Cron (EAT timezone)

```cron
*/5 * * * * cd /path/to/project && python abws/scripts/monitor_cron.py >> logs/monitor.log 2>&1
```
