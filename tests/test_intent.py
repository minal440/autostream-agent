import pytest

from autostream.intent import classify_intent, rule_intent
from tests.conftest import FakeLLM


@pytest.mark.parametrize("message, expected", [
    ("hi", "greeting"),
    ("Hello again!", "greeting"),
    ("hi, how much is Pro?", "inquiry"),
    ("Which plan has 4K?", "inquiry"),     # v1 bug: "which" contains "hi", so this was a greeting
    ("I want to sign up", "high_intent"),
    ("Let's get started", "high_intent"),
    ("Can I get a refund?", "inquiry"),
])
def test_rules(message, expected):
    assert rule_intent(message) == expected


@pytest.mark.parametrize("message", ["this is great", "which one?", "ship it", "nothing else"])
def test_words_containing_hi_are_not_greetings(message):
    # v1 used substring checks, so "this", "which", "ship" and "nothing" all counted as "hi"
    assert rule_intent(message) != "greeting"


def test_llm_structured_output_is_used():
    assert classify_intent("price?", FakeLLM('{"intent": "inquiry"}')) == ("inquiry", "llm")


def test_llm_json_inside_extra_text_is_extracted():
    assert classify_intent("buy", FakeLLM('Sure! {"intent": "high_intent"}')) == ("high_intent", "llm")


def test_invalid_llm_label_falls_back_to_rules():
    assert classify_intent("hello", FakeLLM('{"intent": "shopping"}')) == ("greeting", "rules")


def test_llm_failure_falls_back_to_rules():
    llm = FakeLLM(error=TimeoutError("network down"))
    assert classify_intent("I want to subscribe", llm) == ("high_intent", "rules")
