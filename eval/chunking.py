"""Chunk-size experiment: how does chunk size change retrieval and answer accuracy?

    python eval/chunking.py                 # writes eval/chunking_<embedder>.md
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from autostream.agent import AutoStreamAgent  # noqa: E402
from autostream.embeddings import get_embedder  # noqa: E402
from run_eval import evaluate, pct  # noqa: E402

SIZES = [150, 300, 600]


def main() -> None:
    rows, scores = [], []
    name = ""
    for size in SIZES:
        agent = AutoStreamAgent(embedder=get_embedder(), llm=None, chunk_size=size)
        name = agent.embedder.name
        r = evaluate(agent)
        rows.append(f"| {size} | {len(agent.store.chunks)} | {pct(r['hit@1'])} | {pct(r['hit@3'])} | "
                    f"{pct(r['answer_accuracy'])} |")
        scores.append((r["answer_accuracy"], r["hit@1"], -abs(size - 300), size))
        print(rows[-1])
    best = max(scores)[-1]
    lines = [f"# Chunk-size experiment ({name} embeddings, extractive answers)", "",
             "| Chunk size (chars) | Chunks | Hit@1 | Hit@3 | Answer accuracy |",
             "| --- | --- | --- | --- | --- |", *rows, "",
             f"Best here: **{best} characters** (highest answer accuracy, then hit@1). Very small chunks "
             "split a fact from the sentence that gives it context; very large chunks mix several topics "
             "in one vector, which blurs similarity. `CHUNK_SIZE` in `autostream/config.py` follows this table."]
    out = Path(__file__).resolve().parent / f"chunking_{name}.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
