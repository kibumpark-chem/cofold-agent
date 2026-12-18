"""The five conditions, behind one protocol.

The comparison is only meaningful if the conditions differ in exactly the way
being claimed. So all five receive the same :class:`Budget`, the same
:class:`GateThresholds`, the same tools and the same scored results; what varies
is who decides what to run:

===========================  ==========================================
``default_af3``              one shot, no retry, no diagnosis
``heuristic``                fixed rules, no model
``single_agent``             one model with the tools and no roles
``multi_agent_no_playbook``  Planner/Executor/Verifier, no playbook
``multi_agent_full``         Planner/Executor/Verifier with the playbook
===========================  ==========================================

Every condition is judged by the *same gates*. A condition cannot award itself
an accept, which is the only way the comparison means anything.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol, runtime_checkable

from ...agents.budget import Budget
from ...agents.gates import GateThresholds
from ...agents.state import RunOutcome
from ...llm.base import LLMClient
from ...tools import ToolContext
from ..manifest import ManifestTarget


class ConditionName(str, Enum):
    DEFAULT_AF3 = "default_af3"
    HEURISTIC = "heuristic"
    SINGLE_AGENT = "single_agent"
    MULTI_AGENT_NO_PLAYBOOK = "multi_agent_no_playbook"
    MULTI_AGENT_FULL = "multi_agent_full"

    @property
    def uses_llm(self) -> bool:
        return self in (
            ConditionName.SINGLE_AGENT,
            ConditionName.MULTI_AGENT_NO_PLAYBOOK,
            ConditionName.MULTI_AGENT_FULL,
        )

    @property
    def uses_playbook(self) -> bool:
        return self is ConditionName.MULTI_AGENT_FULL


@dataclass(frozen=True, slots=True)
class ConditionRequest:
    """Everything a condition is given. Identical across conditions by design."""

    target: ManifestTarget
    context: ToolContext
    budget: Budget
    thresholds: GateThresholds
    executor: Callable
    """Runs one action and returns an `ExecutionResult`. Shared by all conditions."""
    client: LLMClient | None = None
    seeds: int = 1
    samples: int = 5
    references_dir: object | None = None
    extra: dict = field(default_factory=dict)


@runtime_checkable
class Condition(Protocol):
    """What every condition implements."""

    name: ConditionName

    async def run(self, request: ConditionRequest) -> RunOutcome: ...


def build(name: ConditionName | str) -> Condition:
    """Construct a condition by name."""
    chosen = ConditionName(name)
    from .default_af3 import DefaultAF3
    from .heuristic import HeuristicPipeline
    from .multi_agent import MultiAgent
    from .single_agent import SingleAgent

    if chosen is ConditionName.DEFAULT_AF3:
        return DefaultAF3()
    if chosen is ConditionName.HEURISTIC:
        return HeuristicPipeline()
    if chosen is ConditionName.SINGLE_AGENT:
        return SingleAgent()
    return MultiAgent(chosen)


ALL_CONDITIONS: tuple[ConditionName, ...] = tuple(ConditionName)

__all__ = [
    "ALL_CONDITIONS",
    "Condition",
    "ConditionName",
    "ConditionRequest",
    "build",
]
