# AutoStream Agent

A conversational AI agent for **AutoStream**, a fictional video-editing SaaS for creators. It answers questions from the company's **PDF documents** with retrieval-augmented generation (RAG), checks every answer for **hallucinations**, and captures sales leads through a validated tool call. It's built as a **LangGraph** state graph.

> **v2 (Dec 2026)** is a rewrite of the first rule-based version. v1 matched keywords and returned fixed text from a JSON file. v2 adds real retrieval over PDFs, an LLM, a hallucination check, evaluation and CI.

## What it does

```
You: Which plan has 4K?
Bot: The Pro plan costs $79 per month. It includes unlimited videos, 4K resolution exports and AI captions.
     (Source: AutoStream_Pricing.pdf)
You: Do you sell pizza?
Bot: I don't have that information. I can help with AutoStream's plans, pricing, features and policies...
You: I want to sign up
Bot: Great! Let's get you started. What's your name?
```

## How it works

```
START ─► lead in progress? ── yes ─► collect_lead (validate field, call CRM tool when complete) ─► END
              │ no
              ▼
          classify ── greeting ─► greet ─► END
              │      high_intent ─► start_lead ─► END
              │ inquiry / unknown
              ▼
          retrieve ── best score too low ─► no_answer ("I don't have that information") ─► END
              │
              ▼
          generate (LLM, or document sentences if no LLM) ─► verify (hallucination check) ─► END
```

| Part | File | How |
| --- | --- | --- |
| Document ingestion | `autostream/ingest.py` | Reads PDFs with `pypdf` and packs whole sentences into ~300-character chunks with one sentence of overlap |
| Embeddings | `autostream/embeddings.py` | `sentence-transformers` (all-MiniLM-L6-v2) locally, or TF-IDF when no model is available |
| Vector store | `autostream/store.py` | Chroma collection with cosine similarity and stable tie-breaking |
| Intent | `autostream/intent.py` | LLM with structured JSON output validated by Pydantic; falls back to word-boundary rules |
| Answering | `autostream/agent.py` | LLM answers only from the retrieved context; with no LLM, the most relevant source sentences are quoted |
| Hallucination check | `autostream/grounding.py` | Each answer sentence is checked against the sources, see below |
| Lead tool | `autostream/tools.py` | Pydantic-validated name, email and platform; CRM call retried with exponential backoff |
| Memory | `autostream/agent.py` | LangGraph `MemorySaver` keeps each conversation's state by session id |
| API | `api.py` | FastAPI `POST /chat` and `GET /health` |

### The hallucination check

Each sentence of an answer must pass four tests against the retrieved text. If an LLM answer fails, the agent replaces it with sentences quoted from the documents.

1. **Quantities with units:** "$99 per month" or "10 GB" must appear in the sources. Checking the unit catches "10 GB" even though "10 videos" exists.
2. **Names:** product and company names (Snapchat, PayPal, Windows) must appear in the sources.
3. **Meaning:** the sentence must be similar to at least one source sentence.
4. **Polarity:** a sentence that nearly matches a source must not flip its negation ("has a desktop app" against "there is no desktop app").

## Results

Measured on 24 golden questions (20 answerable, 4 out of scope) and 20 hallucination cases (10 correct answers, 10 wrong ones). Run `python eval/run_eval.py` to reproduce.

| Metric | TF-IDF, no LLM |
| --- | --- |
| Retrieval hit@1 | 95% |
| Retrieval hit@3 | 100% |
| Answer accuracy | 88% |
| Out-of-scope refusal | 100% |
| Hallucinations caught | 90% |
| Correct answers wrongly flagged | 10% |

**Chunk-size experiment** (`python eval/chunking.py`): 300-character chunks gave the best answer accuracy (88%) and hit@1 (95%), against 83% / 90% for 150 characters and 88% / 90% for 600.

**Known limits:**
- The dataset is small and was written alongside the code, so treat the numbers as a regression baseline, not a benchmark.
- TF-IDF matches words, not meaning. "What languages do captions support?" also pulls in the support policy because of the word "support". The neural embedder handles this better.
- The thresholds for `sentence-transformers` in `config.py` are starting values. Run the evaluation with that embedder and adjust them.

## Run it

```bash
git clone https://github.com/minal440/autostream-agent
cd autostream-agent
pip install -r requirements.txt
pip install sentence-transformers          # optional, recommended: real neural embeddings

python app.py --debug                       # chat in the terminal, with intent/grounding details
uvicorn api:app --reload                    # REST API on http://localhost:8000/docs
```

**Choosing the LLM** (set environment variables):

| Setting | Uses |
| --- | --- |
| `GROQ_API_KEY=...` | Groq, Llama 3.1 8B (set `LLM_MODEL` to change the model) |
| `LLM_PROVIDER=ollama` | A local model through Ollama (default `llama3.2:3b`) |
| `LLM_PROVIDER=none` | No LLM: answers are quoted straight from the documents |

## Tests and CI

```bash
pip install -r requirements-dev.txt
pytest -q                                   # 49 tests
```

The tests cover ingestion, intent rules, the hallucination check, the lead tool's validation and retries, and the full graph. They use a fake LLM to test good, malformed, failing and hallucinating responses. Two tests are **evaluation gates**: they fail the build if retrieval, answer accuracy, refusals or hallucination detection fall below the recorded baseline.

GitHub Actions runs everything on every push and pull request, and writes the evaluation table to the run summary.

## Project layout

```
autostream/      agent package (ingest, embeddings, store, intent, grounding, tools, llm, agent)
docs/            the knowledge base: pricing, FAQ and policy PDFs (regenerate with scripts/make_docs.py)
eval/            golden questions, hallucination cases, evaluation and chunking scripts, results
tests/           pytest suite
app.py, api.py   command line and REST API
```
