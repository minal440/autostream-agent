import json
from pathlib import Path

import pytest

from autostream.grounding import check_grounding

EVAL = Path(__file__).resolve().parent.parent / "eval"


def report(agent, question, answer):
    sources = [h.chunk.text for h in agent.store.search(question, 3)]
    return check_grounding(answer, sources, agent.embedder, agent.thresholds["min_grounding"])


def test_correct_answer_is_grounded(agent):
    r = report(agent, "How much is Pro?", "The Pro plan costs $79 per month.")
    assert r.grounded and r.score == 1.0


def test_wrong_price_is_flagged(agent):
    r = report(agent, "How much is Pro?", "The Pro plan costs $99 per month.")
    assert not r.grounded and "$99" in r.reasons[0]


def test_number_must_match_its_unit(agent):
    # "10" appears in the documents ("10 videos"), but "10 GB" does not
    r = report(agent, "What is the max upload?", "The maximum upload size is 10 GB per video.")
    assert not r.grounded and "10 gb" in r.reasons[0]


def test_unknown_names_are_flagged(agent):
    r = report(agent, "Can I export to Snapchat?", "AutoStream exports directly to Snapchat with one click.")
    assert not r.grounded and "snapchat" in r.reasons[0]


def test_flipped_negation_is_flagged(agent):
    r = report(agent, "Are my videos used for training?", "Your videos are used to train AI models.")
    assert not r.grounded and "negation" in r.reasons[0]


def test_partly_wrong_answer_gets_partial_score(agent):
    r = report(agent, "How much is Pro?", "The Pro plan costs $79 per month. It includes 8K exports for free.")
    assert r.score == pytest.approx(0.5)


def test_detection_rate_on_hallucination_set(agent):
    """Regression gate: CI fails if a change makes the check catch fewer hallucinations."""
    cases = [json.loads(l) for l in (EVAL / "hallucinations.jsonl").read_text().splitlines() if l.strip()]
    bad = [c for c in cases if c["hallucinated"]]
    good = [c for c in cases if not c["hallucinated"]]
    caught = sum(not report(agent, c["question"], c["answer"]).grounded for c in bad)
    false_alarms = sum(not report(agent, c["question"], c["answer"]).grounded for c in good)
    assert caught / len(bad) >= 0.8
    assert false_alarms / len(good) <= 0.2
