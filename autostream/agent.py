"""The AutoStream agent as a LangGraph state graph.

One call to `chat()` runs one user turn through the graph:

    START -> (lead in progress?) -> collect_lead -> END
          -> classify -> greeting     -> greet -> END
                      -> high_intent  -> start_lead -> END
                      -> inquiry/unknown -> retrieve -> (relevant?) -> no_answer -> END
                                                                   -> generate -> verify -> END

A MemorySaver checkpointer keeps each conversation's state between turns, keyed by thread_id.
"""
from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import config
from .embeddings import Embedder, get_embedder
from .grounding import check_grounding
from .ingest import load_corpus, split_sentences
from .intent import classify_intent
from .llm import LLM, get_llm
from .store import VectorStore
from .tools import Lead, capture_lead, validate_field

LEAD_FIELDS = ["name", "email", "platform"]
QUESTIONS = {
    "name": "Great! Let's get you started. What's your name?",
    "email": "Thanks! What's your email address?",
    "platform": "Which platform do you create for? (YouTube, Instagram, TikTok...)",
}
REASK = {
    "name": "What's your name?",
    "email": "What's your email address?",
    "platform": "Which platform do you create for?",
}
NO_ANSWER = ("I don't have that information. I can help with AutoStream's plans, pricing, "
             "features and policies, or get you started.")

GENERATE_SYSTEM = (
    "You are AutoStream's assistant. Answer the question using ONLY the context below. "
    "If the context does not contain the answer, reply exactly: I don't have that information. "
    "Answer in 1 to 3 short sentences. Do not invent prices, numbers or features."
)


class AgentState(TypedDict, total=False):
    message: str
    intent: str
    intent_method: str
    lead_stage: bool
    awaiting: str | None
    lead: dict[str, str]
    hits: list[dict[str, Any]]   # plain dicts (id, source, text, score) so the checkpointer can store them
    answer: str
    answer_method: str          # "llm", "extractive" or "extractive-fallback"
    sources: list[str]
    grounding: float
    reply: str
    lead_ref: str | None


class AutoStreamAgent:
    def __init__(self, embedder: Embedder | None = None, llm: LLM | None | str = "auto",
                 chunk_size: int = config.CHUNK_SIZE) -> None:
        self.embedder = embedder or get_embedder()
        self.llm = get_llm() if llm == "auto" else llm
        self.store = VectorStore(load_corpus(config.DOCS_DIR, chunk_size), self.embedder)
        self.thresholds = config.THRESHOLDS[self.embedder.name]
        self.graph = self._build_graph()

    # ---------- nodes ----------
    def _classify(self, state: AgentState) -> AgentState:
        intent, method = classify_intent(state["message"], self.llm)
        return {"intent": intent, "intent_method": method}

    def _greet(self, state: AgentState) -> AgentState:
        return {"reply": "Hello! I can help with AutoStream's pricing, features and policies, or get you started."}

    def _start_lead(self, state: AgentState) -> AgentState:
        return {"lead_stage": True, "awaiting": "name", "lead": {}, "reply": QUESTIONS["name"]}

    def _collect_lead(self, state: AgentState) -> AgentState:
        field = state["awaiting"]
        error = validate_field(field, state["message"])
        if error:
            return {"reply": f"Sorry, {error}. {REASK[field]}"}
        lead = {**state.get("lead", {}), field: state["message"]}
        remaining = [f for f in LEAD_FIELDS if f not in lead]
        if remaining:
            return {"lead": lead, "awaiting": remaining[0], "reply": QUESTIONS[remaining[0]]}
        # the tool is only called once every field is collected and valid
        ref = capture_lead(Lead(**lead))
        return {"lead": lead, "lead_stage": False, "awaiting": None, "lead_ref": ref,
                "reply": f"You're all set, {Lead(**lead).name}! Our team will contact you soon. (Ref {ref})"}

    def _retrieve(self, state: AgentState) -> AgentState:
        hits = self.store.search(state["message"], config.TOP_K)
        return {"hits": [{"id": h.chunk.id, "source": h.chunk.source, "text": h.chunk.text,
                          "score": round(h.score, 4)} for h in hits]}

    def _no_answer(self, state: AgentState) -> AgentState:
        return {"reply": NO_ANSWER, "sources": [], "grounding": 1.0, "answer_method": "refused"}

    def _generate(self, state: AgentState) -> AgentState:
        hits = state["hits"]
        if self.llm is not None:
            context = "\n".join(f"[{h['source']}] {h['text']}" for h in hits)
            try:
                answer = self.llm.complete(GENERATE_SYSTEM, f"Context:\n{context}\n\nQuestion: {state['message']}")
                return {"answer": answer, "answer_method": "llm"}
            except Exception:
                pass  # retries exhausted: answer from the documents instead
        return {"answer": self._extractive(state["message"], hits), "answer_method": "extractive"}

    def _verify(self, state: AgentState) -> AgentState:
        hits = state["hits"]
        answer, method = state["answer"], state["answer_method"]
        if answer.strip().lower().startswith("i don't have that information"):
            return {"reply": NO_ANSWER, "sources": [], "grounding": 1.0}
        report = check_grounding(answer, [h["text"] for h in hits], self.embedder,
                                 self.thresholds["min_grounding"])
        if not report.grounded and method == "llm":
            # the LLM said something the documents don't support: replace it with quoted text
            answer, method = self._extractive(state["message"], hits), "extractive-fallback"
            report = check_grounding(answer, [h["text"] for h in hits], self.embedder,
                                     self.thresholds["min_grounding"])
        # cite the documents the answer's sentences come from; for a paraphrased LLM answer, the best hit
        used = {h["source"] for h in hits if any(sent in h["text"] for sent in split_sentences(answer))}
        sources = sorted(used) or [hits[0]["source"]]
        return {"answer": answer, "answer_method": method, "grounding": report.score, "sources": sources,
                "reply": f"{answer}\n(Source: {', '.join(sources)})"}

    # ---------- helpers ----------
    def _extractive(self, question: str, hits: list[dict[str, Any]], max_sentences: int = 2) -> str:
        """No-LLM answer built from the source sentences most similar to the question.

        - A second sentence is kept only if it is nearly as relevant as the best one (>= 60%).
        - A sentence that repeats one already chosen (similarity > 0.8) is skipped.
        - A sentence starting with "It"/"This"/"They" brings its previous sentence, so the
          answer still says what "it" is.
        """
        sentences: list[str] = []
        previous: dict[str, str] = {}
        for h in hits:
            chunk_sentences = split_sentences(h["text"])
            for i, s in enumerate(chunk_sentences):
                if s not in sentences and len(s.split()) >= 4:
                    sentences.append(s)
                    if i > 0:
                        previous[s] = chunk_sentences[i - 1]
        vectors = self.embedder.embed(sentences)
        scores = vectors @ self.embedder.embed([question])[0]
        order = [int(i) for i in np.argsort(scores)[::-1]]
        chosen = [order[0]]
        for i in order[1:]:
            if len(chosen) == max_sentences or scores[i] < 0.6 * scores[order[0]]:
                break
            if all(float(vectors[i] @ vectors[j]) < 0.8 for j in chosen):
                chosen.append(i)
        parts: list[str] = []
        for i in sorted(chosen):
            s = sentences[i]
            if s.split()[0] in {"It", "This", "They", "These"} and s in previous and previous[s] not in parts:
                parts.append(previous[s])
            parts.append(s)
        return " ".join(parts)

    # ---------- graph ----------
    def _build_graph(self):
        g = StateGraph(AgentState)
        for name, node in [("classify", self._classify), ("greet", self._greet),
                           ("start_lead", self._start_lead), ("collect_lead", self._collect_lead),
                           ("retrieve", self._retrieve), ("no_answer", self._no_answer),
                           ("generate", self._generate), ("verify", self._verify)]:
            g.add_node(name, node)

        g.add_conditional_edges(START, lambda s: "collect_lead" if s.get("lead_stage") else "classify")
        g.add_conditional_edges("classify", lambda s: {"greeting": "greet", "high_intent": "start_lead"}
                                .get(s["intent"], "retrieve"))
        g.add_conditional_edges("retrieve", lambda s: "generate" if s["hits"] and
                                s["hits"][0]["score"] >= self.thresholds["min_retrieval"] else "no_answer")
        g.add_edge("generate", "verify")
        for terminal in ["greet", "start_lead", "collect_lead", "no_answer", "verify"]:
            g.add_edge(terminal, END)
        return g.compile(checkpointer=MemorySaver())

    def chat(self, message: str, thread_id: str = "default") -> dict[str, Any]:
        """Run one user turn and return the resulting state (reply, intent, sources, grounding...)."""
        fresh = {"message": message, "reply": "", "sources": [], "lead_ref": None,
                 "answer_method": None, "grounding": None, "hits": []}
        return self.graph.invoke(fresh,
                                 config={"configurable": {"thread_id": thread_id}})
