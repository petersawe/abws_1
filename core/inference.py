"""
ABWS Inference Client — dual-mode: Anthropic API or local Ollama.
Switch via ABWS_INFERENCE_MODE=api|ollama in environment.
"""

from __future__ import annotations

import os
import json
import asyncio
import time
import logging
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx

logger = logging.getLogger("abws.inference")

# ── Model maps ────────────────────────────────────────────────────────────────

API_MODELS: dict[str, str] = {
    "orchestrator":  "claude-opus-4-6",
    "market":        "claude-sonnet-4-6",
    "product":       "claude-sonnet-4-6",
    "content":       "claude-sonnet-4-6",
    "consulting":    "claude-opus-4-6",
    "revenue":       "claude-sonnet-4-6",
    "oss":           "claude-sonnet-4-6",
    "research":      "claude-sonnet-4-6",
    "devex":         "claude-sonnet-4-6",
    "monitor":       "claude-haiku-4-5-20251001",
}

OLLAMA_MODELS: dict[str, str] = {
    "orchestrator":  "qwen2.5:72b",
    "market":        "qwen2.5:32b",
    "product":       "qwen2.5-coder:32b",
    "content":       "qwen2.5:32b",
    "consulting":    "qwen2.5:72b",
    "revenue":       "qwen2.5:32b",
    "oss":           "llama3.1:8b",
    "research":      "qwen2.5:72b",
    "devex":         "qwen2.5-coder:32b",
    "monitor":       "qwen2.5:7b",
}

NIM_MODELS: dict[str, str] = {
    "research":      "nvidia/nemotron-4-340b-instruct",
}


# ── Response dataclass ────────────────────────────────────────────────────────

@dataclass
class InferenceResponse:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    backend: str = "api"
    raw: dict = field(default_factory=dict)

    @property
    def cost_usd(self) -> float:
        """Rough cost estimate; Ollama = $0."""
        if self.backend == "ollama":
            return 0.0
        # Approximate Anthropic pricing (USD per 1M tokens)
        rates = {
            "claude-opus-4-6":            (15.0, 75.0),
            "claude-sonnet-4-6":          (3.0,  15.0),
            "claude-haiku-4-5-20251001":  (0.25, 1.25),
        }
        in_rate, out_rate = rates.get(self.model, (3.0, 15.0))
        return (self.input_tokens * in_rate + self.output_tokens * out_rate) / 1_000_000


# ── Client ────────────────────────────────────────────────────────────────────

class InferenceClient:
    """
    Unified client for Anthropic API and Ollama.

    Usage:
        client = InferenceClient(agent_role="market")
        resp = await client.complete(messages=[{"role": "user", "content": "..."}])
    """

    def __init__(
        self,
        agent_role: str,
        mode: str | None = None,
        system: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.2,
    ):
        self.agent_role = agent_role
        self.mode = mode or os.getenv("ABWS_INFERENCE_MODE", "api")
        self.system = system
        self.max_tokens = max_tokens
        self.temperature = temperature

        # Resolve model name
        if self.mode == "ollama":
            self.model = os.getenv(
                f"ABWS_OLLAMA_MODEL_{agent_role.upper()}",
                OLLAMA_MODELS.get(agent_role, "qwen2.5:32b"),
            )
            self.base_url = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        elif self.mode == "nim":
            self.model = NIM_MODELS.get(agent_role, "nvidia/nemotron-4-340b-instruct")
            self.base_url = "https://integrate.api.nvidia.com/v1"
        else:
            self.model = os.getenv(
                f"ABWS_API_MODEL_{agent_role.upper()}",
                API_MODELS.get(agent_role, "claude-sonnet-4-6"),
            )
            self.base_url = "https://api.anthropic.com"

    # ── Public API ────────────────────────────────────────────────────────────

    async def complete(
        self,
        messages: list[dict],
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> InferenceResponse:
        """Send messages and return a normalised InferenceResponse."""
        t0 = time.monotonic()
        sys_prompt = system or self.system or ""
        max_tok = max_tokens or self.max_tokens
        temp = temperature if temperature is not None else self.temperature

        if self.mode == "ollama":
            resp = await self._ollama_complete(messages, sys_prompt, max_tok, temp)
        elif self.mode == "nim":
            resp = await self._nim_complete(messages, sys_prompt, max_tok, temp)
        else:
            resp = await self._anthropic_complete(messages, sys_prompt, max_tok, temp)

        resp.latency_ms = (time.monotonic() - t0) * 1000
        logger.debug(
            "inference agent=%s backend=%s model=%s tokens=%d/%d latency=%.0fms",
            self.agent_role,
            self.mode,
            self.model,
            resp.input_tokens,
            resp.output_tokens,
            resp.latency_ms,
        )
        return resp

    async def stream(
        self,
        messages: list[dict],
        system: str | None = None,
    ) -> AsyncIterator[str]:
        """Stream tokens as they arrive (API mode only; Ollama streams natively)."""
        sys_prompt = system or self.system or ""
        if self.mode == "api":
            async for chunk in self._anthropic_stream(messages, sys_prompt):
                yield chunk
        else:
            # Ollama streaming
            async for chunk in self._ollama_stream(messages, sys_prompt):
                yield chunk

    # ── Anthropic ─────────────────────────────────────────────────────────────

    async def _anthropic_complete(
        self,
        messages: list[dict],
        system: str,
        max_tokens: int,
        temperature: float,
    ) -> InferenceResponse:
        api_key = os.environ["ANTHROPIC_API_KEY"]
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": messages,
        }
        if system:
            body["system"] = system

        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(
                f"{self.base_url}/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json=body,
            )
            r.raise_for_status()
            data = r.json()

        text = "".join(
            block.get("text", "")
            for block in data.get("content", [])
            if block.get("type") == "text"
        )
        usage = data.get("usage", {})
        return InferenceResponse(
            text=text,
            model=self.model,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            backend="api",
            raw=data,
        )

    async def _anthropic_stream(
        self, messages: list[dict], system: str
    ) -> AsyncIterator[str]:
        api_key = os.environ["ANTHROPIC_API_KEY"]
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "stream": True,
            "messages": messages,
        }
        if system:
            body["system"] = system

        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json=body,
            ) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if line.startswith("data: "):
                        payload = line[6:]
                        if payload == "[DONE]":
                            break
                        try:
                            event = json.loads(payload)
                            if event.get("type") == "content_block_delta":
                                delta = event.get("delta", {})
                                if delta.get("type") == "text_delta":
                                    yield delta.get("text", "")
                        except json.JSONDecodeError:
                            pass

    # ── Ollama ────────────────────────────────────────────────────────────────

    async def _resolve_ollama_model(self) -> str:
        """
        Return the best available Ollama model, auto-selecting if the
        configured model isn't pulled. Never crashes — falls back to self.model.
        """
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                r = await client.get(f"{self.base_url}/api/tags")
                if r.status_code != 200:
                    return self.model
                pulled = [m["name"] for m in r.json().get("models", [])]
                if not pulled:
                    logger.warning(
                        "\n\n  ⚠  No Ollama models pulled yet.\n"
                        "  Quick start:  ollama pull qwen2.5:7b   (4.7 GB)\n"
                        "  Lightweight:  ollama pull llama3.2:3b  (2.0 GB)\n"
                        "  Code tasks:   ollama pull qwen2.5-coder:7b\n"
                    )
                    return self.model

                configured = self.model
                # Exact or family match
                for p in pulled:
                    if p == configured or p.startswith(configured.split(":")[0] + ":"):
                        return p

                # Auto-select best available by preference order
                preference = [
                    "qwen2.5:72b", "qwen2.5:32b", "qwen2.5:14b", "qwen2.5:7b",
                    "qwen2.5-coder:32b", "qwen2.5-coder:14b", "qwen2.5-coder:7b",
                    "llama3.1:70b", "llama3.1:8b", "llama3.2:3b",
                    "mistral:7b", "phi3:medium", "phi3:mini",
                ]
                for pref in preference:
                    for p in pulled:
                        if p == pref or p.startswith(pref.split(":")[0] + ":"):
                            logger.warning(
                                "  Model '%s' not found → using '%s' instead.\n"
                                "  To use configured:  ollama pull %s\n"
                                "  Available: %s",
                                configured, p, configured, pulled,
                            )
                            return p

                logger.warning("Using first available model '%s' (wanted '%s')", pulled[0], configured)
                return pulled[0]

        except Exception:
            return self.model

    async def _ollama_complete(
        self,
        messages: list[dict],
        system: str,
        max_tokens: int,
        temperature: float,
    ) -> InferenceResponse:
        model = await self._resolve_ollama_model()

        ollama_messages = []
        if system:
            ollama_messages.append({"role": "system", "content": system})
        ollama_messages.extend(messages)

        body = {
            "model": model,   # resolved — auto-selected from available models
            "messages": ollama_messages,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        }

        try:
            async with httpx.AsyncClient(timeout=300) as client:
                r = await client.post(
                    f"{self.base_url}/api/chat",
                    json=body,
                )
                if r.status_code == 404:
                    raise RuntimeError(
                        f"\n\n  Model '{model}' not found in Ollama.\n"
                        f"  Fix:  ollama pull {model}\n"
                        f"  Then retry.  (Ollama host: {self.base_url})\n"
                    )
                r.raise_for_status()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                raise RuntimeError(
                    f"\n\n  Model '{model}' not found in Ollama.\n"
                    f"  Fix:  ollama pull {model}\n"
                ) from exc
            raise
        data = r.json()

        text = data.get("message", {}).get("content", "")
        return InferenceResponse(
            text=text,
            model=model,
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            backend="ollama",
            raw=data,
        )

    async def _ollama_stream(
        self, messages: list[dict], system: str
    ) -> AsyncIterator[str]:
        model = await self._resolve_ollama_model()
        ollama_messages = []
        if system:
            ollama_messages.append({"role": "system", "content": system})
        ollama_messages.extend(messages)

        body = {
            "model": model,
            "messages": ollama_messages,
            "stream": True,
        }

        async with httpx.AsyncClient(timeout=300) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=body,
            ) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if line.strip():
                        try:
                            event = json.loads(line)
                            chunk = event.get("message", {}).get("content", "")
                            if chunk:
                                yield chunk
                        except json.JSONDecodeError:
                            pass

    # ── NIM ───────────────────────────────────────────────────────────────────

    async def _nim_complete(
        self,
        messages: list[dict],
        system: str,
        max_tokens: int,
        temperature: float,
    ) -> InferenceResponse:
        """NVIDIA NIM — OpenAI-compatible endpoint."""
        api_key = os.environ["NVIDIA_API_KEY"]
        nim_messages = []
        if system:
            nim_messages.append({"role": "system", "content": system})
        nim_messages.extend(messages)

        body = {
            "model": self.model,
            "messages": nim_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "content-type": "application/json",
                },
                json=body,
            )
            r.raise_for_status()
            data = r.json()

        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return InferenceResponse(
            text=text,
            model=self.model,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            backend="nim",
            raw=data,
        )


# ── Health check ──────────────────────────────────────────────────────────────

async def health_check(mode: str = "ollama") -> dict[str, Any]:
    """Verify the selected backend is reachable."""
    client = InferenceClient("monitor", mode=mode)
    try:
        resp = await client.complete(
            messages=[{"role": "user", "content": "Reply with: OK"}],
            max_tokens=10,
        )
        return {"status": "ok", "backend": mode, "model": client.model, "reply": resp.text}
    except Exception as exc:
        return {"status": "error", "backend": mode, "error": str(exc)}


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "api"
    result = asyncio.run(health_check(mode))
    print(json.dumps(result, indent=2))
