"""Structured calling: recovery, retry accounting, and no default provider."""

from __future__ import annotations

import json

import pytest
from pydantic import BaseModel, Field

from cofold_agent.errors import InvalidInputError, MissingDependencyError
from cofold_agent.llm import PROVIDERS, build_client
from cofold_agent.llm.base import (
    Message,
    StructuredCallError,
    Usage,
    extract_json,
    schema_instructions,
)
from cofold_agent.llm.mock import MockLLM


class Answer(BaseModel):
    verdict: str
    score: float = Field(ge=0.0, le=1.0)


MESSAGES = [Message("user", "decide")]


# ------------------------------------------------------------------- extraction
@pytest.mark.parametrize(
    "text",
    [
        '{"verdict": "ok", "score": 0.5}',
        '```json\n{"verdict": "ok", "score": 0.5}\n```',
        '```\n{"verdict": "ok", "score": 0.5}\n```',
        'Sure! Here you go:\n{"verdict": "ok", "score": 0.5}\nHope that helps.',
        '  \n {"verdict": "ok", "score": 0.5}  \n ',
    ],
)
def test_json_is_recovered_from_the_shapes_models_actually_emit(text: str):
    # Not leniency about the schema -- the object is still validated. It is
    # refusing to spend another call on a formatting artifact.
    assert extract_json(text) == {"verdict": "ok", "score": 0.5}


@pytest.mark.parametrize("text", ["", "no json here", "[1, 2, 3]", "{broken"])
def test_unrecoverable_text_raises(text: str):
    with pytest.raises(ValueError):
        extract_json(text)


def test_schema_instructions_carry_the_schema():
    text = schema_instructions(Answer)
    assert "verdict" in text and "score" in text
    assert "JSON" in text


# --------------------------------------------------------------------- retries
def test_a_valid_reply_is_returned_on_the_first_attempt():
    client = MockLLM([{"verdict": "ok", "score": 0.5}])
    result = client.structured(MESSAGES, Answer)
    assert result.value.verdict == "ok"
    assert len(result.records) == 1
    assert result.records[0].valid


def test_an_invalid_reply_is_retried_with_the_validation_error():
    client = MockLLM(["not json", {"verdict": "ok", "score": 0.5}])
    result = client.structured(MESSAGES, Answer)
    assert result.value.score == 0.5
    assert [r.valid for r in result.records] == [False, True]

    # The retry was told what was wrong, which is what makes it worth making.
    retry_prompt = client.calls[1][0][-1].content
    assert "not valid Answer" in retry_prompt


def test_a_schema_violation_is_reported_field_by_field():
    client = MockLLM([{"verdict": "ok", "score": 9.0}, {"verdict": "ok", "score": 0.5}])
    result = client.structured(MESSAGES, Answer)
    assert result.value.score == 0.5
    assert "score" in result.records[0].error


def test_giving_up_raises_a_typed_error_naming_the_schema():
    client = MockLLM(["nope"] * 3)
    with pytest.raises(StructuredCallError, match="Answer"):
        client.structured(MESSAGES, Answer, max_attempts=3)


def test_the_attempt_limit_is_honoured():
    client = MockLLM(["nope"] * 10)
    with pytest.raises(StructuredCallError):
        client.structured(MESSAGES, Answer, max_attempts=2)
    assert len(client.calls) == 2


def test_usage_is_summed_across_attempts():
    client = MockLLM(
        ["bad", {"verdict": "ok", "score": 0.1}],
        usage=Usage(prompt_tokens=10, completion_tokens=5),
    )
    result = client.structured(MESSAGES, Answer)
    assert result.usage.total == 30


# -------------------------------------------------------------------- the mock
def test_the_mock_can_answer_from_the_prompt():
    def responder(messages, schema):
        text = messages[-1].content
        return json.dumps({"verdict": "yes" if "good" in text else "no", "score": 0.5})

    client = MockLLM(responder=responder)
    assert client.structured([Message("user", "a good model")], Answer).value.verdict == "yes"
    assert client.structured([Message("user", "a bad model")], Answer).value.verdict == "no"


def test_running_out_of_scripted_replies_is_an_explicit_failure():
    # Silently repeating the last reply would make a test pass for the wrong
    # reason, so it is an error instead.
    client = MockLLM([{"verdict": "ok", "score": 0.1}])
    client.structured(MESSAGES, Answer)
    with pytest.raises(AssertionError, match="ran out of scripted replies"):
        client.structured(MESSAGES, Answer)


def test_a_default_reply_covers_an_open_ended_run():
    client = MockLLM([], default={"verdict": "ok", "score": 0.2})
    for _ in range(3):
        assert client.structured(MESSAGES, Answer).value.verdict == "ok"


# ----------------------------------------------------------------- the factory
def test_there_is_no_default_provider():
    # An unconfigured run must not start spending on a backend nobody chose.
    with pytest.raises(InvalidInputError, match="no LLM provider chosen"):
        build_client("")


def test_an_unknown_provider_names_the_real_ones():
    with pytest.raises(InvalidInputError) as excinfo:
        build_client("hal9000")
    for provider in PROVIDERS:
        assert provider in str(excinfo.value)


def test_mock_is_the_only_provider_that_needs_no_configuration():
    assert build_client("mock").provider == "mock"
    for provider in ("anthropic", "gemini", "openai"):
        with pytest.raises(MissingDependencyError):
            build_client(provider)


def test_a_missing_key_is_reported_without_revealing_anything(monkeypatch):
    pytest.importorskip("anthropic", reason="the anthropic extra is not installed")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(MissingDependencyError) as excinfo:
        build_client("anthropic")
    assert "ANTHROPIC_API_KEY" in str(excinfo.value)
