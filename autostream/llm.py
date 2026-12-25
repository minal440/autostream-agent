"""LLM access through one OpenAI-compatible client.

Groq and Ollama both speak the OpenAI API, so one client covers both.
Set LLM_PROVIDER to "groq" (needs GROQ_API_KEY), "ollama" (needs Ollama running locally)
or "none" (no LLM: the agent answers with sentences taken straight from the documents).
"""
from __future__ import annotations

import os
from typing import Protocol

from .retry import retry

PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.1-8b-instant"),
    "ollama": ("http://localhost:11434/v1", None, "llama3.2:3b"),
}


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class OpenAICompatibleLLM:
    def __init__(self, provider: str) -> None:
        from openai import OpenAI
        base_url, key_var, default_model = PROVIDERS[provider]
        api_key = os.environ[key_var] if key_var else "ollama"
        self.model = os.getenv("LLM_MODEL", default_model)
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=30)

    @retry(attempts=3, base_delay=1.0)
    def complete(self, system: str, user: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model, temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return (response.choices[0].message.content or "").strip()


def get_llm() -> LLM | None:
    """Return an LLM client, or None when no provider is configured."""
    provider = os.getenv("LLM_PROVIDER", "groq" if os.getenv("GROQ_API_KEY") else "none").lower()
    if provider == "none":
        return None
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown LLM_PROVIDER {provider!r}; use groq, ollama or none")
    return OpenAICompatibleLLM(provider)
