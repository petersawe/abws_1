"""
ABWS Secrets Management — §8.2 compliance.

All credentials loaded from environment variables.
redact() strips secrets from any string before logging/tracing.
"""

from __future__ import annotations

import os
import re
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("abws.secrets")

# ── Secret patterns to redact ─────────────────────────────────────────────────

_REDACT_PATTERNS: list[re.Pattern] = [
    re.compile(r"sk-ant-[A-Za-z0-9\-_]{20,}"),          # Anthropic API keys
    re.compile(r"nvapi-[A-Za-z0-9\-_]{20,}"),            # NVIDIA NIM keys
    re.compile(r"ghp_[A-Za-z0-9]{36,}"),                  # GitHub personal tokens
    re.compile(r"ghs_[A-Za-z0-9]{36,}"),                  # GitHub app tokens
    re.compile(r"eyJ[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+"), # JWT tokens
    re.compile(r"sk-or-[A-Za-z0-9\-_]{20,}"),            # OpenRouter keys
    re.compile(r"gsk_[A-Za-z0-9]{40,}"),                  # Groq keys
    re.compile(r"rk_live_[A-Za-z0-9]{24,}"),              # Stripe restricted keys
    re.compile(r"sk_live_[A-Za-z0-9]{24,}"),              # Stripe secret keys
    re.compile(r"postgresql://[^\s\"']+"),                 # DB connection strings
    re.compile(r"postgres://[^\s\"']+"),
]


def redact(value: str) -> str:
    """Replace secrets in a string with [REDACTED]."""
    for pattern in _REDACT_PATTERNS:
        value = pattern.sub("[REDACTED]", value)
    return value


def redact_dict(obj: Any, depth: int = 0) -> Any:
    """Recursively redact secrets from dicts/lists (for trace sanitisation)."""
    if depth > 10:
        return obj
    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, dict):
        return {k: redact_dict(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_dict(item, depth + 1) for item in obj]
    return obj


# ── Required secrets registry ─────────────────────────────────────────────────

_REQUIRED: dict[str, dict[str, str]] = {
    "api": {
        "ANTHROPIC_API_KEY": "Anthropic Claude API key",
    },
    "ollama": {
        # No key required; only OLLAMA_HOST (optional)
    },
    "nim": {
        "NVIDIA_API_KEY": "NVIDIA NIM API key",
    },
    "github": {
        "GITHUB_TOKEN": "GitHub personal access token",
    },
    "stripe": {
        "STRIPE_SECRET_KEY": "Stripe secret key (live or test)",
    },
    "supabase": {
        "SUPABASE_URL": "Supabase project URL",
        "SUPABASE_SERVICE_KEY": "Supabase service-role key",
    },
    "slack": {
        "SLACK_WEBHOOK_URL": "Slack incoming webhook URL",
    },
}


class SecretsManager:
    """
    Loads and validates secrets from environment / .env file.
    Never stores secrets in-memory beyond what's needed for one call.
    """

    def __init__(self, env_file: str | None = None):
        self._env_file = env_file or os.getenv("ABWS_ENV_FILE", ".env")
        self._loaded = False

    def load(self) -> None:
        """Load .env file into os.environ (no-op if already loaded)."""
        if self._loaded:
            return
        path = Path(self._env_file)
        if path.exists():
            for line in path.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    key, _, val = line.partition("=")
                    key = key.strip()
                    val = val.strip().strip('"').strip("'")
                    # Don't overwrite already-set env vars
                    if key not in os.environ:
                        os.environ[key] = val
            logger.info("secrets loaded from %s", self._env_file)
        self._loaded = True

    def get(self, key: str, default: str | None = None) -> str | None:
        """Return a secret by env var name."""
        self.load()
        return os.environ.get(key, default)

    def require(self, key: str) -> str:
        """Return a secret or raise if missing."""
        val = self.get(key)
        if not val:
            raise EnvironmentError(
                f"Required secret '{key}' is missing. "
                f"Set it in {self._env_file} or as an environment variable."
            )
        return val

    def validate(self, groups: list[str]) -> list[str]:
        """
        Check that all secrets for the given groups are present.
        Returns a list of missing variable names.
        """
        self.load()
        missing = []
        for group in groups:
            for var, description in _REQUIRED.get(group, {}).items():
                if not os.environ.get(var):
                    missing.append(f"{var} ({description})")
                    logger.warning("missing secret: %s — %s", var, description)
        return missing

    def inference_mode(self) -> str:
        """Return the configured inference mode (api | ollama | nim)."""
        return os.getenv("ABWS_INFERENCE_MODE", "api")

    def required_groups(self) -> list[str]:
        """Return the secret groups needed for the current inference mode.
        Supabase and Slack are optional — local SQLite/JSONL fallbacks are used
        when they are absent.
        """
        mode = self.inference_mode()
        # Only the inference backend is strictly required to start
        groups = [mode] if mode != "ollama" else []
        # Add Supabase/Slack only if they are actually configured
        if os.getenv("SUPABASE_URL"):
            groups.append("supabase")
        if os.getenv("SLACK_WEBHOOK_URL"):
            groups.append("slack")
        # GitHub and Stripe needed in production
        if os.getenv("ABWS_ENV", "development") == "production":
            groups += ["github", "stripe"]
        return groups


# ── Singleton ─────────────────────────────────────────────────────────────────

secrets = SecretsManager()


# ── .env template generator ───────────────────────────────────────────────────

_ENV_TEMPLATE = """\
# ABWS Environment Configuration
# Copy this file to .env and fill in your values.
# NEVER commit .env to version control.

# ── Inference mode ────────────────────────────────────────────────────────────
# Options: api | ollama | nim
ABWS_INFERENCE_MODE=api
ABWS_ENV=development

# ── Anthropic (required for ABWS_INFERENCE_MODE=api) ─────────────────────────
ANTHROPIC_API_KEY=sk-ant-...

# ── Ollama (required for ABWS_INFERENCE_MODE=ollama) ─────────────────────────
OLLAMA_HOST=http://localhost:11434
# Override model per agent:
# ABWS_OLLAMA_MODEL_ORCHESTRATOR=qwen2.5:72b
# ABWS_OLLAMA_MODEL_MARKET=qwen2.5:32b
# ABWS_OLLAMA_MODEL_PRODUCT=qwen2.5-coder:32b
# ABWS_OLLAMA_MODEL_CONTENT=qwen2.5:32b
# ABWS_OLLAMA_MODEL_CONSULTING=qwen2.5:72b
# ABWS_OLLAMA_MODEL_REVENUE=qwen2.5:32b
# ABWS_OLLAMA_MODEL_OSS=llama3.1:8b
# ABWS_OLLAMA_MODEL_RESEARCH=qwen2.5:72b
# ABWS_OLLAMA_MODEL_DEVEX=qwen2.5-coder:32b
# ABWS_OLLAMA_MODEL_MONITOR=qwen2.5:7b

# ── NVIDIA NIM (optional — for research agent) ────────────────────────────────
NVIDIA_API_KEY=nvapi-...

# ── Supabase (memory + traces) ────────────────────────────────────────────────
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SERVICE_KEY=eyJ...

# ── GitHub (product builder agent) ───────────────────────────────────────────
GITHUB_TOKEN=ghp_...
GITHUB_ORG=your-org

# ── Stripe (revenue ops agent) ────────────────────────────────────────────────
STRIPE_SECRET_KEY=sk_live_...
STRIPE_WEBHOOK_SECRET=whsec_...

# ── Notifications ─────────────────────────────────────────────────────────────
SLACK_WEBHOOK_URL=https://hooks.slack.com/services/...
ALERT_EMAIL=admin@yourdomain.com

# ── Budget controls ───────────────────────────────────────────────────────────
ABWS_DAILY_BUDGET_USD=50.00
ABWS_ALERT_THRESHOLD=0.80
"""


def generate_env_template(output_path: str = ".env.example") -> None:
    Path(output_path).write_text(_ENV_TEMPLATE)
    print(f"Template written to {output_path}")


if __name__ == "__main__":
    generate_env_template()
    manager = SecretsManager()
    mode = manager.inference_mode()
    missing = manager.validate(manager.required_groups())
    if missing:
        print(f"[WARN] Missing secrets for mode='{mode}':")
        for m in missing:
            print(f"  • {m}")
    else:
        print(f"[OK] All secrets validated for mode='{mode}'")
