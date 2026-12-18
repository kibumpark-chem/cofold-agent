"""Provider-agnostic structured calling.

One method: give a Pydantic schema and some messages, get back a validated
instance of that schema. Providers differ in how they are asked for structured
output; none of that difference reaches the agent code.

Two things are deliberate. **There is no default provider** — an unconfigured
run cannot silently start billing a backend, so ``--provider`` is required and
``MockLLM`` is the only client that works without configuration. And **retries
are bounded and recorded**: a model that returns something unparseable is asked
again, at most ``max_attempts`` times, with the validation error fed back; if it
still fails, that is a :class:`StructuredCallError` the state machine handles,
not an exception that ends the run.

Keys come from the environment. They are never logged, never written to a
trajectory, and never included in an error message.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from ..errors import CofoldError, ErrorCode

T = TypeVar("T", bound=BaseModel)

DEFAULT_MAX_ATTEMPTS = 3


class StructuredCallError(CofoldError):
    """A model could not be made to produce the requested schema."""

    code = ErrorCode.INVALID_INPUT


@dataclass(frozen=True, slots=True)
class Message:
    role: str
    content: str


@dataclass(frozen=True, slots=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True, slots=True)
class CallRecord:
    """What happened on one attempt, for the trajectory."""

    prompt: str
    response: str
    usage: Usage
    duration_s: float
    attempt: int
    valid: bool
    error: str = ""


@dataclass
class StructuredResult:
    value: BaseModel | None
    records: list[CallRecord] = field(default_factory=list)

    @property
    def usage(self) -> Usage:
        return Usage(
            prompt_tokens=sum(r.usage.prompt_tokens for r in self.records),
            completion_tokens=sum(r.usage.completion_tokens for r in self.records),
        )


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> dict:
    """Pull a JSON object out of a model's reply.

    Models wrap JSON in prose or code fences even when told not to. Recovering
    it is not leniency about the schema — the parsed object is still validated
    — it is refusing to spend another call on a formatting artifact.
    """
    candidate = text.strip()
    fenced = _FENCE.search(candidate)
    if fenced:
        candidate = fenced.group(1).strip()
    try:
        parsed = json.loads(candidate)
    except ValueError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("no JSON object found in the response") from None
        parsed = json.loads(candidate[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError(f"expected a JSON object, got {type(parsed).__name__}")
    return parsed


class LLMClient(ABC):
    """What every provider implements."""

    provider: str = "abstract"
    model: str = ""

    @abstractmethod
    def complete(self, messages: list[Message], *, schema: type[BaseModel]) -> tuple[str, Usage]:
        """One raw call. Returns the text and whatever usage was reported."""

    def structured(
        self,
        messages: list[Message],
        schema: type[T],
        *,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ) -> StructuredResult:
        """Call until the reply validates against ``schema``, or give up.

        Each retry is told what was wrong with the last reply, which is what
        makes a second attempt worth more than a repeat of the first.
        """
        import time

        records: list[CallRecord] = []
        conversation = list(messages)

        for attempt in range(1, max_attempts + 1):
            started = time.monotonic()
            text, usage = self.complete(conversation, schema=schema)
            duration = time.monotonic() - started
            prompt_text = "\n".join(message.content for message in conversation)

            try:
                value = schema.model_validate(extract_json(text))
            except (ValidationError, ValueError) as exc:
                problem = _describe(exc)
                records.append(
                    CallRecord(prompt_text, text, usage, duration, attempt, False, problem)
                )
                if attempt == max_attempts:
                    raise StructuredCallError(
                        f"{self.provider}/{self.model} did not produce valid "
                        f"{schema.__name__} in {max_attempts} attempts: {problem}",
                        schema=schema.__name__,
                        attempts=max_attempts,
                    ) from None
                conversation = [
                    *conversation,
                    Message("assistant", text),
                    Message(
                        "user",
                        f"That reply was not valid {schema.__name__}: {problem}\n"
                        f"Reply with only a JSON object matching the schema.",
                    ),
                ]
                continue

            records.append(CallRecord(prompt_text, text, usage, duration, attempt, True))
            return StructuredResult(value=value, records=records)

        raise StructuredCallError("unreachable")  # pragma: no cover


def _describe(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        problems = [
            f"{'.'.join(str(p) for p in error['loc']) or '<root>'}: {error['msg']}"
            for error in exc.errors(include_url=False)[:5]
        ]
        return "; ".join(problems)
    return str(exc)


def schema_instructions(schema: type[BaseModel]) -> str:
    """The schema, as text to append to a system prompt."""
    return (
        "Reply with a single JSON object and nothing else. It must validate "
        f"against this JSON Schema:\n{json.dumps(schema.model_json_schema(), indent=2)}"
    )
