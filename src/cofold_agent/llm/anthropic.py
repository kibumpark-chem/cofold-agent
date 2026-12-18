"""Anthropic provider. Needs cofold-agent[anthropic]."""

from __future__ import annotations

import os

from pydantic import BaseModel

from ..errors import MissingDependencyError
from .base import LLMClient, Message, Usage, schema_instructions

DEFAULT_MODEL = "claude-sonnet-4-5"
KEY_ENV = "ANTHROPIC_API_KEY"


class AnthropicClient(LLMClient):
    provider = "anthropic"

    def __init__(self, model: str | None = None, *, max_tokens: int = 4096) -> None:
        try:
            import anthropic
        except ImportError as exc:
            raise MissingDependencyError(
                "the anthropic provider needs cofold-agent[anthropic]", package="anthropic"
            ) from exc
        if not os.environ.get(KEY_ENV):
            raise MissingDependencyError(
                f"${KEY_ENV} is not set. Use a key provisioned by your institution or "
                f"organization where that is the applicable policy.",
                env_var=KEY_ENV,
            )
        self.model = model or DEFAULT_MODEL
        self.max_tokens = max_tokens
        self._client = anthropic.Anthropic()

    def complete(self, messages: list[Message], *, schema: type[BaseModel]) -> tuple[str, Usage]:
        system = [m.content for m in messages if m.role == "system"]
        system.append(schema_instructions(schema))
        turns = [
            {"role": m.role, "content": m.content} for m in messages if m.role != "system"
        ] or [{"role": "user", "content": "Proceed."}]

        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system="\n\n".join(system),
            messages=turns,
        )
        text = "".join(block.text for block in response.content if block.type == "text")
        usage = Usage(
            prompt_tokens=getattr(response.usage, "input_tokens", 0),
            completion_tokens=getattr(response.usage, "output_tokens", 0),
        )
        return text, usage
