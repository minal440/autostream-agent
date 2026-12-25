"""REST API for the agent, so other apps (a website widget, WhatsApp via Twilio) can call it.

    uvicorn api:app --reload
    curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
         -d '{"message": "How much is Pro?", "session_id": "abc"}'
"""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from autostream.agent import AutoStreamAgent

app = FastAPI(title="AutoStream Agent API", version="2.0")
agent = AutoStreamAgent()


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(default="default", max_length=100)


class ChatResponse(BaseModel):
    reply: str
    intent: str | None = None
    sources: list[str] = []
    grounding: float | None = None
    lead_ref: str | None = None


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "embedder": agent.embedder.name}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    state = agent.chat(request.message, request.session_id)
    return ChatResponse(reply=state["reply"], intent=state.get("intent"), sources=state.get("sources", []),
                        grounding=state.get("grounding"), lead_ref=state.get("lead_ref"))
