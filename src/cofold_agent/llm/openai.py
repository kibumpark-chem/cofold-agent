"""OpenAI provider. Needs cofold-agent[openai]."""

from __future__ import annotations

import os

from pydantic import BaseModel

from ..errors import MissingDependencyError
from .base import LLMClient, Message, Usage, schema_instructions

DEFAULT_MODEL = "gpt-4.1"
KEY_ENV = "OPENAI_API_KEY"


class OpenAIClient(LLMClient):
    provider = "openai"

    def __init__(self, model: str | None = None, *, max_tokens: int = 4096) -> None:
        try:
            import openai
        except ImportError as exc:
            raise MissingDependencyError(
                "the openai provider needs cofold-agent[openai]", package="openai"
            ) from exc
        if not os.environ.get(KEY_ENV):
            raise MissingDependencyError(
                f"${KEY_ENV} is not set. Use a key provisioned by your institution or "
                f"organization where that is the applicable policy.",
                env_var=KEY_ENV,
            )
        self.model = model or DEFAULT_MODEL
        self.max_tokens = max_tokens
        self._client = openai.OpenAI()

    def complete(self, messages: list[Message], *, schema: type[BaseModel]) -> tuple[str, Usage]:
        turns = [{"role": m.role, "content": m.content} for m in messages]
        turns.append({"role": "system", "content": schema_instructions(schema)})
        response = self._client.chat.completions.create(
            model=self.model,
            messages=turns,
            max_tokens=self.max_tokens,
            response_format={"type": "json_object"},
        )
        usage = Usage(
            prompt_tokens=getattr(response.usage, "prompt_tokens", 0),
            completion_tokens=getattr(response.usage, "completion_tokens", 0),
        )
        return response.choices[0].message.content or "", usage
