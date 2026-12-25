"""Evaluate the agent against the golden dataset and the hallucination set.

    python eval/run_eval.py                 # writes eval/results.md
    EMBEDDER=tfidf python eval/run_eval.py  # the light embedder used in CI

Metrics
- Retrieval hit@1 / hit@3: the expected document is the top result / in the top 3.
- Answer accuracy: the reply contains every expected fact (or refuses an out-of-scope question).
- Out-of-scope refusal: off-topic questions get "I don't have that information".
- Hallucination detection: share of wrong answers the grounding check flags (recall),
  and share of correct answers it wrongly flags (false-alarm rate).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autostream.agent import AutoStreamAgent  # noqa: E402
from autostream.grounding import check_grounding  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (EVAL_DIR / name).read_text().splitlines() if line.strip()]


def evaluate(agent: AutoStreamAgent) -> dict[str, float]:
    golden = load("golden.jsonl")
    in_scope = [g for g in golden if g["source"]]
    hit1 = hit3 = correct = refused_ok = 0
    failures = []
    for i, g in enumerate(golden):
        hits = agent.store.search(g["question"], 3)
        state = agent.chat(g["question"], thread_id=f"eval-{i}")
        reply = state["reply"].lower()
        ok = all(f.lower() in reply for f in g["must_include"])
        correct += ok
        if g["source"]:
            hit1 += hits[0].chunk.source == g["source"]
            hit3 += any(h.chunk.source == g["source"] for h in hits)
        else:
            refused_ok += ok
        if not ok:
            failures.append(f"{g['question']} -> {state['reply'].splitlines()[0][:120]}")

    halluc = load("hallucinations.jsonl")
    caught = false_alarms = 0
    for h in halluc:
        sources = [x.chunk.text for x in agent.store.search(h["question"], 3)]
        flagged = not check_grounding(h["answer"], sources, agent.embedder,
                                      agent.thresholds["min_grounding"]).grounded
        caught += flagged and h["hallucinated"]
        false_alarms += flagged and not h["hallucinated"]
    n_bad = sum(h["hallucinated"] for h in halluc)
    n_good = len(halluc) - n_bad
    return {
        "questions": len(golden),
        "hit@1": hit1 / len(in_scope),
        "hit@3": hit3 / len(in_scope),
        "answer_accuracy": correct / len(golden),
        "refusal_accuracy": refused_ok / (len(golden) - len(in_scope)),
        "hallucination_recall": caught / n_bad,
        "false_alarm_rate": false_alarms / n_good,
        "failures": failures,
    }


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def main() -> None:
    agent = AutoStreamAgent()
    llm = getattr(agent.llm, "model", "none (extractive)")
    r = evaluate(agent)
    lines = [
        "# Evaluation results", "",
        f"Embedder: `{agent.embedder.name}` | LLM: `{llm}` | {r['questions']} golden questions, "
        "20 hallucination cases", "",
        "| Metric | Result |", "| --- | --- |",
        f"| Retrieval hit@1 | {pct(r['hit@1'])} |",
        f"| Retrieval hit@3 | {pct(r['hit@3'])} |",
        f"| Answer accuracy | {pct(r['answer_accuracy'])} |",
        f"| Out-of-scope refusal | {pct(r['refusal_accuracy'])} |",
        f"| Hallucinations caught | {pct(r['hallucination_recall'])} |",
        f"| Correct answers wrongly flagged | {pct(r['false_alarm_rate'])} |",
        "", "## Failed questions", "",
    ] + ([f"- {f}" for f in r["failures"]] or ["None."])
    out = EVAL_DIR / f"results_{agent.embedder.name}.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
