"""JSONL trajectory logging.

One line per event, appended as it happens, so a run that dies halfway still
leaves a readable record. This is what the evaluation harness reads, and what
a reviewer reads to decide whether an accept was earned.

Prompts and responses are recorded by **hash and length**, not verbatim. The
hash is enough to prove two runs saw the same prompt, which is what an ablation
needs; storing the text would put sequences and file paths into a log that gets
copied around, and would make the trajectory far larger than the result it
describes.

``log_prompts=True`` adds the text, for local debugging. It is off by default
and has to be asked for, because a trajectory with prompts in it should not be
shared without someone having decided to share it. API keys are never written
here under any setting.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 1


class EventKind(str, Enum):
    RUN_STARTED = "run_started"
    STATE = "state"
    LLM_CALL = "llm_call"
    TOOL_CALL = "tool_call"
    GATE = "gate"
    BUDGET = "budget"
    ERROR = "error"
    RUN_FINISHED = "run_finished"


def digest(text: str, length: int = 16) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:length]


class Event(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: int = SCHEMA_VERSION
    sequence: int = 0
    at: float = Field(default_factory=time.time)
    kind: EventKind
    state: str = ""
    iteration: int = 0
    payload: dict[str, Any] = Field(default_factory=dict)


class TrajectoryLog:
    """Append-only JSONL. Flushed per line so a killed run keeps its history."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        run_id: str = "",
        log_prompts: bool = False,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.log_prompts = log_prompts
        self._sequence = 0
        self._events: list[Event] = []

    # ------------------------------------------------------------------ writing
    def emit(self, kind: EventKind, *, state: str = "", iteration: int = 0, **payload) -> Event:
        self._sequence += 1
        event = Event(
            sequence=self._sequence,
            kind=kind,
            state=state,
            iteration=iteration,
            payload=_safe(payload),
        )
        self._events.append(event)
        with self.path.open("a") as handle:
            handle.write(event.model_dump_json() + "\n")
        return event

    def llm_call(
        self,
        *,
        role: str,
        provider: str,
        model: str,
        prompt: str,
        response: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        duration_s: float = 0.0,
        valid: bool = True,
        attempt: int = 1,
        iteration: int = 0,
        error: str = "",
    ) -> Event:
        """Record a model call. By hash unless `log_prompts` was asked for."""
        text = {"prompt_text": prompt, "response_text": response} if self.log_prompts else {}
        return self.emit(
            EventKind.LLM_CALL,
            state=role,
            iteration=iteration,
            provider=provider,
            model=model,
            prompt_sha=digest(prompt),
            prompt_chars=len(prompt),
            response_sha=digest(response),
            response_chars=len(response),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            duration_s=round(duration_s, 4),
            schema_valid=valid,
            attempt=attempt,
            error=error,
            **text,
        )

    def tool_call(
        self, *, name: str, ok: bool, iteration: int = 0, duration_s: float = 0.0, **payload
    ) -> Event:
        return self.emit(
            EventKind.TOOL_CALL,
            state="execute",
            iteration=iteration,
            tool=name,
            ok=ok,
            duration_s=round(duration_s, 4),
            **payload,
        )

    # ------------------------------------------------------------------ reading
    @property
    def events(self) -> tuple[Event, ...]:
        return tuple(self._events)

    def of_kind(self, kind: EventKind) -> tuple[Event, ...]:
        return tuple(event for event in self._events if event.kind is kind)

    def token_total(self) -> int:
        return sum(
            event.payload.get("prompt_tokens", 0) + event.payload.get("completion_tokens", 0)
            for event in self.of_kind(EventKind.LLM_CALL)
        )

    def schema_validity(self) -> tuple[int, int]:
        """``(valid, total)`` model calls — the tool-call validity metric."""
        calls = self.of_kind(EventKind.LLM_CALL)
        return sum(1 for c in calls if c.payload.get("schema_valid")), len(calls)

    @classmethod
    def read(cls, path: str | os.PathLike[str]) -> list[Event]:
        """Parse a trajectory written earlier."""
        events: list[Event] = []
        for line in Path(path).read_text().splitlines():
            if line.strip():
                events.append(Event.model_validate_json(line))
        return events


_SECRET_HINTS = ("key", "token", "secret", "password", "authorization", "credential")


def _safe(payload: dict[str, Any]) -> dict[str, Any]:
    """Drop anything that looks like a credential, and make the rest serialisable.

    ``token`` appears in both "llm tokens" and "api token", so counts are kept
    by exact name and anything else matching a secret hint is dropped entirely
    rather than redacted in place.
    """
    keep_counts = {"prompt_tokens", "completion_tokens", "llm_tokens", "tokens", "n_tokens"}
    out: dict[str, Any] = {}
    for key, value in payload.items():
        lowered = key.lower()
        if key not in keep_counts and any(hint in lowered for hint in _SECRET_HINTS):
            continue
        out[key] = _jsonable(value)
    return out


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return str(value)
    return value
