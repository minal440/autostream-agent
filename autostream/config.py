"""Tunable settings. Similarity scales differ by embedder, so thresholds do too."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"

CHUNK_SIZE = 300          # characters; chosen from the experiment in eval/chunking.md
TOP_K = 3                 # chunks retrieved per question

# Below MIN_RETRIEVAL the question is treated as out of scope and the agent says it doesn't know.
# Below MIN_GROUNDING an answer sentence counts as unsupported by the sources.
THRESHOLDS = {
    "tfidf": {"min_retrieval": 0.05, "min_grounding": 0.20},
    "sentence-transformers": {"min_retrieval": 0.30, "min_grounding": 0.55},
}
