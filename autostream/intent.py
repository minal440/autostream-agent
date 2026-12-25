"""Intent detection: an LLM classifier with structured output, falling back to rules."""
from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, ValidationError

from .llm import LLM

Intent = Literal["greeting", "high_intent", "inquiry", "unknown"]


class IntentResult(BaseModel):
    intent: Intent


# Whole-word patterns. v1 used plain substring checks, so "which plan" matched "hi"
# and was treated as a greeting. \b word boundaries fix that.
_RULES: list[tuple[Intent, re.Pattern[str]]] = [
    ("high_intent", re.compile(r"\b(buy|subscribe|sign ?up|get started|i want to (join|start|try)|i('| a)?m ready)\b")),
    ("greeting", re.compile(r"^\s*(hi|hello|hey|good (morning|afternoon|evening))\b[\s!.,]*$")),
    ("inquiry", re.compile(r"\b(price|pricing|cost|plan|plans|feature|features|refund|support|trial|caption|"
                           r"export|upload|format|cancel|seat|privacy|data|4k|720p|how|what|can|do|does|is)\b")),
]


_GREETING_START = re.compile(r"^\s*(hi|hello|hey|good (morning|afternoon|evening))\b")


def rule_intent(message: str) -> Intent:
    text = message.lower()
    # a short hello with no question in it ("hello again", "hi there!") is still a greeting
    if _GREETING_START.search(text) and len(text.split()) <= 4 and "?" not in text \
            and not _RULES[0][1].search(text):
        return "greeting"
    for intent, pattern in _RULES:
        if pattern.search(text):
            return intent
    return "unknown"


SYSTEM = (
    "Classify the user's message for a video-editing SaaS assistant. Reply with JSON only, like "
    '{"intent": "inquiry"}. Intents: greeting (only a hello), high_intent (wants to buy, sign up '
    "or start), inquiry (asks about the product, pricing or policies), unknown (anything else)."
)


def classify_intent(message: str, llm: LLM | None) -> tuple[Intent, str]:
    """Return (intent, method). Method is "llm" or "rules", so tests and logs show which path ran."""
    if llm is None:
        return rule_intent(message), "rules"
    try:
        raw = llm.complete(SYSTEM, message)
        match = re.search(r"\{.*\}", raw, re.S)
        return IntentResult.model_validate(json.loads(match.group(0) if match else raw)).intent, "llm"
    except (ValidationError, json.JSONDecodeError, AttributeError):
        # the LLM answered, but not with valid JSON for one of the four intents
        return rule_intent(message), "rules"
    except Exception:
        # network error, timeout or rate limit after retries: never crash the chat
        return rule_intent(message), "rules"
