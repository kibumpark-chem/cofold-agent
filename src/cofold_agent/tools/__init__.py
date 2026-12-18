"""The tool registry.

A tool is declared once, here, and that declaration feeds the Python API, the
CLI and the MCP server. Each has a Pydantic input model, a Pydantic output
model, and a function that is allowed to raise: :func:`run_tool` turns whatever
happens into a :class:`~cofold_agent.types.ToolResult` with timing and
provenance attached, so no caller ever sees a traceback or an untyped error.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from .. import __version__
from ..config import ClusterConfig
from ..errors import CofoldError, InvalidInputError
from ..paths import Workspace
from ..runmode import RunMode
from ..types import Provenance, ToolResult, TypedError, canonical_hash


@dataclass
class ToolContext:  # no slots: cached_property needs a __dict__
    """Everything a tool is allowed to touch.

    Carries the sandbox rather than raw paths, so a tool cannot reach outside it
    even if an input asks it to.
    """

    workspace: Workspace
    run_mode: RunMode = RunMode.DRY_RUN
    config: ClusterConfig = field(default_factory=ClusterConfig)

    @cached_property
    def fragment_cache(self) -> Path:
        """Our own MSA cache, in ``af3fasta``'s layout.

        Derived monomer entries go here, never into the external cache, which is
        a read root. ``af3 --msa-from`` recognises this directory and hard-links
        what it needs.
        """
        return self.workspace.ensure_dir("msa_cache")

    def sidecar_dir(self, key: str) -> Path:
        """Where derived statistics and provenance for ``key`` live.

        Kept in the workspace and indexed by cache key, so an external cache —
        possibly shared with other people — is left exactly as found.
        """
        return self.workspace.ensure_dir(Path("sidecars") / key)


ToolFunction = Callable[[Any, ToolContext], BaseModel]


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    fn: ToolFunction
    summary: str

    def describe(self) -> dict[str, Any]:
        """Schema description, for the MCP server and for documentation."""
        return {
            "name": self.name,
            "summary": self.summary,
            "input_schema": self.input_model.model_json_schema(),
            "output_schema": self.output_model.model_json_schema(),
        }


TOOL_REGISTRY: dict[str, ToolSpec] = {}


def register(
    name: str,
    input_model: type[BaseModel],
    output_model: type[BaseModel],
    summary: str,
) -> Callable[[ToolFunction], ToolFunction]:
    """Declare a tool. Re-registering a name is a programming error."""

    def decorate(fn: ToolFunction) -> ToolFunction:
        if name in TOOL_REGISTRY:
            raise RuntimeError(f"tool {name!r} is already registered")
        TOOL_REGISTRY[name] = ToolSpec(
            name=name,
            input_model=input_model,
            output_model=output_model,
            fn=fn,
            summary=summary,
        )
        return fn

    return decorate


def _json_safe(value: Any) -> Any:
    """Make validation details serialisable.

    Pydantic puts the original exception object in an error's ``ctx``, which
    cannot be JSON-encoded. A typed error that cannot be written to a
    trajectory is no use, so anything exotic becomes its string form.
    """
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def run_tool(name: str, raw_input: BaseModel | dict[str, Any], context: ToolContext) -> ToolResult:
    """Validate, run, and wrap the outcome in a :class:`ToolResult`.

    Input validation failures, declared ``CofoldError``s and unexpected
    exceptions all come back as a typed error on a well-formed result, so a
    caller branches on ``result.ok`` and never on an exception type.
    """
    spec = TOOL_REGISTRY.get(name)
    if spec is None:
        available = ", ".join(sorted(TOOL_REGISTRY)) or "none"
        raise InvalidInputError(f"unknown tool {name!r}; registered: {available}", tool=name)

    started = time.monotonic()

    def provenance(payload: Any, notes: tuple[str, ...] = ()) -> Provenance:
        return Provenance(
            tool=name,
            version=__version__,
            run_mode=context.run_mode,
            inputs_hash=canonical_hash(payload),
            duration_s=round(time.monotonic() - started, 6),
            notes=notes,
        )

    try:
        parsed = (
            raw_input
            if isinstance(raw_input, spec.input_model)
            else spec.input_model.model_validate(raw_input)
        )
    except ValidationError as exc:
        return ToolResult.failure(
            TypedError(
                code=InvalidInputError("").code,
                message=f"invalid input for {name}: {exc.error_count()} problem(s)",
                details={"errors": _json_safe(exc.errors(include_url=False))},
            ),
            provenance(raw_input if isinstance(raw_input, dict) else str(raw_input)),
        )

    try:
        data = spec.fn(parsed, context)
    except CofoldError as exc:
        return ToolResult.failure(TypedError.from_exception(exc), provenance(parsed))
    except Exception as exc:  # noqa: BLE001 - a tool must never raise past here
        return ToolResult.failure(TypedError.from_exception(exc), provenance(parsed))

    return ToolResult.success(data, provenance(parsed))


def _load_builtin_tools() -> None:
    from . import (  # noqa: F401,PLC0415
        cache_slice,
        inspect_msa,
        orthopair_msa,
        perturb_msa,
        run_af3,
        score,
        slurm_monitor,
        steered,
    )


_load_builtin_tools()

__all__ = ["TOOL_REGISTRY", "ToolContext", "ToolSpec", "register", "run_tool"]
