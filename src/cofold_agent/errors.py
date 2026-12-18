"""Typed errors.

Every failure a tool can produce is one of these, carrying a machine-readable
``ErrorCode`` and a ``details`` mapping. Tools never raise out to their caller and
never return a free-form error string: ``ToolResult.error`` is a ``TypedError``
built from one of these, so a planner or the eval harness can branch on the code
rather than pattern-match English.
"""

from __future__ import annotations

from enum import Enum
from typing import Any


class ErrorCode(str, Enum):
    """Machine-readable failure classes."""

    CONFIG_ERROR = "CONFIG_ERROR"
    """The cluster config is missing, unreadable, or internally inconsistent."""

    PATH_ESCAPE = "PATH_ESCAPE"
    """A path resolved outside the workspace it was required to stay inside."""

    INVALID_INPUT = "INVALID_INPUT"
    """Caller-supplied values are self-inconsistent or out of range."""

    NOT_FOUND = "NOT_FOUND"
    """A referenced file, cache entry or prediction does not exist."""

    MISSING_DEPENDENCY = "MISSING_DEPENDENCY"
    """An optional external program or Python package is not installed."""

    EXTERNAL_TOOL_FAILED = "EXTERNAL_TOOL_FAILED"
    """A subprocess ran and exited non-zero."""

    SCHEDULER_ERROR = "SCHEDULER_ERROR"
    """A scheduler command failed or returned something unparseable."""

    INVARIANT_VIOLATION = "INVARIANT_VIOLATION"
    """A guarantee this package makes about its own output did not hold."""

    TIMEOUT = "TIMEOUT"
    """An operation exceeded its allotted time."""

    NOT_IMPLEMENTED = "NOT_IMPLEMENTED"
    """A field or mode is accepted by the schema but not implemented in this version."""


class CofoldError(Exception):
    """Base class for every error this package raises on purpose.

    Args:
        message: Human-readable explanation. Shown to the user as-is.
        details: Structured context (paths, values, dependency names).
    """

    code: ErrorCode = ErrorCode.INVALID_INPUT

    def __init__(self, message: str, **details: Any) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.message


class ConfigError(CofoldError):
    code = ErrorCode.CONFIG_ERROR


class PathEscapeError(CofoldError):
    code = ErrorCode.PATH_ESCAPE


class InvalidInputError(CofoldError):
    code = ErrorCode.INVALID_INPUT


class NotFoundError(CofoldError):
    code = ErrorCode.NOT_FOUND


class MissingDependencyError(CofoldError):
    code = ErrorCode.MISSING_DEPENDENCY


class ExternalToolError(CofoldError):
    code = ErrorCode.EXTERNAL_TOOL_FAILED


class SchedulerError(CofoldError):
    code = ErrorCode.SCHEDULER_ERROR


class InvariantViolation(CofoldError):
    """A guarantee this package makes about its own output did not hold.

    Raised rather than returned: if, say, ``rowalign.compose`` cannot produce
    equal-depth chains, continuing would hand AF3 a silently mispaired MSA.
    """

    code = ErrorCode.INVARIANT_VIOLATION


class TimeoutError_(CofoldError):
    code = ErrorCode.TIMEOUT


class NotImplementedInVersionError(CofoldError):
    """Accepted by the schema, deliberately not implemented in this version.

    Used so a deferred feature fails loudly instead of being silently ignored.
    """

    code = ErrorCode.NOT_IMPLEMENTED
