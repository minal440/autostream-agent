import uuid

from autostream import tools
from tests.conftest import FakeLLM


def new_thread() -> str:
    return uuid.uuid4().hex


def test_greeting(agent):
    assert agent.chat("hello", new_thread())["intent"] == "greeting"


def test_question_is_answered_from_documents_with_source(agent):
    state = agent.chat("Is there a free trial?", new_thread())
    assert "14-day free trial" in state["reply"]
    assert state["sources"] == ["AutoStream_Pricing.pdf"]
    assert state["grounding"] == 1.0


def test_out_of_scope_question_is_refused(agent):
    state = agent.chat("Who won the cricket world cup?", new_thread())
    assert "don't have that information" in state["reply"]
    assert state["sources"] == []


def test_lead_flow_validates_and_calls_tool_only_at_the_end(agent):
    thread, before = new_thread(), len(tools.captured)
    assert "name" in agent.chat("I want to sign up", thread)["reply"]
    assert "email" in agent.chat("Minal", thread)["reply"]
    retry = agent.chat("not-an-email", thread)["reply"]
    assert "valid email" in retry
    assert len(tools.captured) == before                    # nothing saved yet
    agent.chat("minal@example.com", thread)
    final = agent.chat("YouTube", thread)
    assert final["lead_ref"] and "all set, Minal" in final["reply"]
    assert tools.captured[-1].email == "minal@example.com"
    assert len(tools.captured) == before + 1


def test_conversations_are_kept_separate(agent):
    a, b = new_thread(), new_thread()
    agent.chat("I want to sign up", a)
    # thread b is not in the lead flow, so its question is answered normally
    assert "$79" in agent.chat("How much is the Pro plan per month?", b)["reply"]
    assert "email" in agent.chat("Minal", a)["reply"]


def test_llm_answer_is_used_when_grounded(make_agent):
    agent = make_agent(FakeLLM("The Pro plan costs $79 per month."))
    state = agent.chat("How much is Pro?", new_thread())
    assert state["answer_method"] == "llm" and "$79" in state["reply"]


def test_hallucinated_llm_answer_is_replaced(make_agent):
    agent = make_agent(FakeLLM("The Pro plan costs $99 per month and includes 8K exports."))
    state = agent.chat("How much is Pro?", new_thread())
    assert state["answer_method"] == "extractive-fallback"
    assert "$99" not in state["reply"] and "$79" in state["reply"]


def test_llm_saying_it_does_not_know_is_respected(make_agent):
    agent = make_agent(FakeLLM("I don't have that information."))
    state = agent.chat("What is the Pro plan's API rate limit?", new_thread())
    assert "don't have that information" in state["reply"]


def test_llm_failure_falls_back_to_document_answer(make_agent):
    agent = make_agent(FakeLLM(error=ConnectionError("Groq down")))
    state = agent.chat("Is there a free trial?", new_thread())
    assert state["answer_method"] == "extractive" and "14-day" in state["reply"]
