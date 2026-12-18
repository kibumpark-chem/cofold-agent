"""Provider-agnostic LLM access. No default provider: one must be chosen."""

from __future__ import annotations

from ..errors import InvalidInputError, MissingDependencyError
from .base import (
    LLMClient,
    Message,
    StructuredCallError,
    StructuredResult,
    Usage,
    extract_json,
    schema_instructions,
)
from .mock import MockLLM

PROVIDERS = ("anthropic", "gemini", "openai", "mock")

ENV_VAR = "COFOLD_LLM_PROVIDER"


def build_client(provider: str, model: str | None = None, **kwargs) -> LLMClient:
    """Construct a client for a named provider.

    There is deliberately no default: an unconfigured run must not start
    spending on a backend nobody chose.
    """
    name = (provider or "").strip().lower()
    if not name:
        raise InvalidInputError(
            f"no LLM provider chosen; pass --provider or set ${ENV_VAR} to one of: "
            f"{', '.join(PROVIDERS)}"
        )
    if name == "mock":
        return MockLLM(model=model or "mock-1", **kwargs)
    if name == "anthropic":
        from .anthropic import AnthropicClient

        return AnthropicClient(model=model, **kwargs)
    if name == "gemini":
        from .gemini import GeminiClient

        return GeminiClient(model=model, **kwargs)
    if name == "openai":
        from .openai import OpenAIClient

        return OpenAIClient(model=model, **kwargs)
    raise InvalidInputError(
        f"unknown LLM provider {provider!r}; choose one of: {', '.join(PROVIDERS)}",
        provider=provider,
    )


__all__ = [
    "ENV_VAR",
    "PROVIDERS",
    "LLMClient",
    "Message",
    "MissingDependencyError",
    "MockLLM",
    "StructuredCallError",
    "StructuredResult",
    "Usage",
    "build_client",
    "extract_json",
    "schema_instructions",
]
