import os
import sys
from pathlib import Path

# Tests use the light TF-IDF embedder and no real LLM, so they need no API key or model download.
os.environ["EMBEDDER"] = "tfidf"
os.environ["LLM_PROVIDER"] = "none"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from autostream.agent import AutoStreamAgent  # noqa: E402
from autostream.embeddings import TfidfEmbedder  # noqa: E402


class FakeLLM:
    """Stands in for Groq/Ollama. Returns a fixed reply, or raises to simulate a network failure."""

    def __init__(self, reply: str = "", error: Exception | None = None) -> None:
        self.reply, self.error, self.calls = reply, error, 0

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        if self.error:
            raise self.error
        return self.reply


@pytest.fixture(scope="session")
def agent() -> AutoStreamAgent:
    return AutoStreamAgent(embedder=TfidfEmbedder(), llm=None)


@pytest.fixture
def make_agent():
    def _make(llm) -> AutoStreamAgent:
        return AutoStreamAgent(embedder=TfidfEmbedder(), llm=llm)
    return _make
