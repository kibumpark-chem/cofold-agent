"""Gemini provider (google-genai). Needs cofold-agent[gemini]."""

from __future__ import annotations

import os

from pydantic import BaseModel

from ..errors import MissingDependencyError
from .base import LLMClient, Message, Usage, schema_instructions

DEFAULT_MODEL = "gemini-2.5-pro"
KEY_ENVS = ("GOOGLE_API_KEY", "GEMINI_API_KEY")


class GeminiClient(LLMClient):
    provider = "gemini"

    def __init__(self, model: str | None = None, *, max_tokens: int = 4096) -> None:
        try:
            from google import genai
        except ImportError as exc:
            raise MissingDependencyError(
                "the gemini provider needs cofold-agent[gemini]", package="google-genai"
            ) from exc
        if not any(os.environ.get(name) for name in KEY_ENVS):
            raise MissingDependencyError(
                f"none of {' or '.join('$' + n for n in KEY_ENVS)} is set. Use a key "
                f"provisioned by your institution or organization where that is the "
                f"applicable policy.",
                env_vars=list(KEY_ENVS),
            )
        self.model = model or DEFAULT_MODEL
        self.max_tokens = max_tokens
        self._genai = genai
        self._client = genai.Client()

    def complete(self, messages: list[Message], *, schema: type[BaseModel]) -> tuple[str, Usage]:
        system = [m.content for m in messages if m.role == "system"]
        system.append(schema_instructions(schema))
        body = "\n\n".join(m.content for m in messages if m.role != "system")

        response = self._client.models.generate_content(
            model=self.model,
            contents=body or "Proceed.",
            config=self._genai.types.GenerateContentConfig(
                system_instruction="\n\n".join(system),
                max_output_tokens=self.max_tokens,
                response_mime_type="application/json",
            ),
        )
        metadata = getattr(response, "usage_metadata", None)
        usage = Usage(
            prompt_tokens=getattr(metadata, "prompt_token_count", 0) or 0,
            completion_tokens=getattr(metadata, "candidates_token_count", 0) or 0,
        )
        return response.text or "", usage
