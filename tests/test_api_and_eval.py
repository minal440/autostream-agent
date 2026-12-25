import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

from api import app  # noqa: E402
from run_eval import evaluate  # noqa: E402

client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_chat_endpoint_returns_answer_and_sources():
    body = client.post("/chat", json={"message": "What file formats can I upload?", "session_id": "api-1"}).json()
    assert "MP4" in body["reply"] and body["sources"] == ["AutoStream_FAQ.pdf"]


def test_empty_message_is_rejected():
    assert client.post("/chat", json={"message": ""}).status_code == 422


def test_golden_dataset_does_not_regress(agent):
    """Regression gate: CI fails if retrieval or answers get worse than the recorded baseline."""
    r = evaluate(agent)
    assert r["hit@3"] >= 0.95
    assert r["answer_accuracy"] >= 0.85
    assert r["refusal_accuracy"] == 1.0
