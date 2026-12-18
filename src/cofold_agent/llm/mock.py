"""A scripted client, so the whole machine is testable without a provider.

This is the only client that runs unconfigured, and it is what the test suite
and the offline evaluation conditions use. It can be told to return specific
replies, to return malformed output so recovery is exercised, or to answer from
a callable that inspects the prompt.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence

from pydantic import BaseModel

from .base import LLMClient, Message, Usage

Responder = Callable[[list[Message], type[BaseModel]], str]


class MockLLM(LLMClient):
    """Replays scripted replies in order.

    Args:
        replies: Each item is returned for one call. A ``dict`` or
            ``BaseModel`` is serialised to JSON; a ``str`` is returned as-is,
            which is how malformed output is scripted.
        responder: Called instead, when the reply should depend on the prompt.
        default: Returned once the script runs out. Without one, running out
            is an error rather than a silent repeat of the last answer.
    """

    provider = "mock"

    def __init__(
        self,
        replies: Sequence[object] | None = None,
        *,
        responder: Responder | None = None,
        default: object | None = None,
        model: str = "mock-1",
        usage: Usage | None = None,
    ) -> None:
        self.model = model
        self._replies = list(replies or [])
        self._responder = responder
        self._default = default
        self._usage = usage or Usage(prompt_tokens=100, completion_tokens=50)
        self.calls: list[tuple[list[Message], type[BaseModel]]] = []

    def complete(self, messages: list[Message], *, schema: type[BaseModel]) -> tuple[str, Usage]:
        self.calls.append((list(messages), schema))
        if self._responder is not None:
            return self._responder(messages, schema), self._usage
        if self._replies:
            return _render(self._replies.pop(0)), self._usage
        if self._default is not None:
            return _render(self._default), self._usage
        raise AssertionError(
            f"MockLLM ran out of scripted replies on call {len(self.calls)} "
            f"for {schema.__name__}; add one or pass default="
        )

    @property
    def remaining(self) -> int:
        return len(self._replies)


def _render(reply: object) -> str:
    if isinstance(reply, BaseModel):
        return reply.model_dump_json()
    if isinstance(reply, (dict, list)):
        return json.dumps(reply)
    return str(reply)
