"""Hallucination check: is every sentence of an answer supported by the retrieved text?

Each answer sentence must pass four tests against the retrieved sources:
1. Quantities: every number, together with its unit ("4 GB", "$79 per", "14-day"), appears in
   the sources. Checking the unit matters: "10 GB" must fail even though "10 videos" exists.
2. Names: every capitalised name or product term (Snapchat, PayPal, Windows) appears in the sources.
3. Meaning: the sentence is similar enough to at least one source sentence.
4. Polarity: if the sentence closely matches a source sentence, both are positive or both
   negative. "There is a desktop app" against "there is no desktop app" fails.
The groundedness score is the share of answer sentences that pass all four.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .embeddings import Embedder
from .ingest import split_sentences

_QUANTITY = re.compile(r"(\$?\d+(?:[.,]\d+)?)(?:\s*-\s*|\s+)?([a-zA-Z%]+)?")
_NAME = re.compile(r"\b(?:[A-Z][a-zA-Z0-9]+|[a-z]+[A-Z][a-zA-Z0-9]*)\b")
_NEGATION = re.compile(r"\b(no|not|never|cannot|can't|don't|doesn't|isn't|aren't|won't|without)\b", re.I)
_POLARITY_CHECK_SIMILARITY = 0.5   # only compare polarity for near-identical statements


def _quantities(text: str) -> set[tuple[str, str]]:
    return {(n, (u or "").lower()) for n, u in _QUANTITY.findall(text)}


def _names(sentence: str) -> set[str]:
    words = sentence.split()
    body = " ".join(words[1:])           # the first word is capitalised anyway
    return {m.lower() for m in _NAME.findall(body)}


@dataclass(frozen=True)
class GroundingReport:
    score: float                                         # 0.0 to 1.0
    unsupported: list[str] = field(default_factory=list)  # answer sentences that failed
    reasons: list[str] = field(default_factory=list)      # why each one failed

    @property
    def grounded(self) -> bool:
        return not self.unsupported


def check_grounding(answer: str, sources: list[str], embedder: Embedder,
                    min_similarity: float) -> GroundingReport:
    answer_sentences = [s for s in split_sentences(answer) if len(s.split()) >= 3]
    if not answer_sentences:
        return GroundingReport(1.0)
    source_text = " ".join(sources)
    source_lower = source_text.lower()
    source_quantities = _quantities(source_text)
    source_numbers = {n for n, _ in source_quantities}
    source_sentences = split_sentences(source_text)

    similarity = embedder.embed(answer_sentences) @ embedder.embed(source_sentences).T
    unsupported, reasons = [], []
    for i, sentence in enumerate(answer_sentences):
        best = int(np.argmax(similarity[i]))
        reason = None
        for number, unit in _quantities(sentence):
            if (unit and (number, unit) not in source_quantities) or number not in source_numbers:
                reason = f"quantity '{(number + ' ' + unit).strip()}' not in sources"
                break
        if reason is None:
            missing = [n for n in _names(sentence) if n not in source_lower]
            if missing:
                reason = f"names not in sources: {', '.join(sorted(missing))}"
        if reason is None and float(similarity[i, best]) < min_similarity:
            reason = f"low similarity ({float(similarity[i, best]):.2f})"
        if reason is None and float(similarity[i, best]) >= _POLARITY_CHECK_SIMILARITY and \
                bool(_NEGATION.search(sentence)) != bool(_NEGATION.search(source_sentences[best])):
            reason = "contradicts the source (negation flipped)"
        if reason:
            unsupported.append(sentence)
            reasons.append(reason)
    return GroundingReport(1 - len(unsupported) / len(answer_sentences), unsupported, reasons)
