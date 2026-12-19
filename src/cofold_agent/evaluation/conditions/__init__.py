"""The six conditions, behind one protocol.

The comparison is only meaningful if the conditions differ in exactly the way
being claimed. So all six receive the same :class:`Budget`, the same
:class:`GateThresholds`, the same tools, the same inspection diagnostics and the
same scored results; what varies is who decides what to run:

===========================  ==========================================
``default_af3``              one shot, no retry, no diagnosis
``heuristic``                fixed rules, no model
``single_agent_ungated``     one model; its own ``Accept`` is the verdict
``single_agent``             one model, gates decide
``multi_agent_no_playbook``  Planner/Executor/Verifier, no playbook
``multi_agent_full``         Planner/Executor/Verifier with the playbook
===========================  ==========================================

The three ablation axes each move one thing:

* ``multi_agent_full`` vs ``default_af3``/``heuristic`` -- does an agent help?
* ``multi_agent_full`` vs ``multi_agent_no_playbook`` -- does the playbook help?
  One class serves both, so there is no second code path for the difference to
  hide in.
* ``multi_agent_no_playbook`` vs ``single_agent`` -- do the roles help? Both get
  the same diagnostics and the same gates; only the planner/verifier split and
  the critique step differ.

``single_agent_ungated`` is the control for the gates themselves. It is the one
condition that *can* award itself an accept, and it exists to measure what the
gates are catching: its scores, flags and DockQ are computed exactly as
everywhere else, so an accept it grants over a clashing, non-contacting or
over-cropped interface is counted rather than quietly prevented. Everywhere
else, a condition cannot award itself an accept, which is the only way the rest
of the comparison means anything.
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
    SINGLE_AGENT_UNGATED = "single_agent_ungated"
    SINGLE_AGENT = "single_agent"
    MULTI_AGENT_NO_PLAYBOOK = "multi_agent_no_playbook"
    MULTI_AGENT_FULL = "multi_agent_full"

    @property
    def uses_llm(self) -> bool:
        return self in (
            ConditionName.SINGLE_AGENT_UNGATED,
            ConditionName.SINGLE_AGENT,
            ConditionName.MULTI_AGENT_NO_PLAYBOOK,
            ConditionName.MULTI_AGENT_FULL,
        )

    @property
    def uses_playbook(self) -> bool:
        return self is ConditionName.MULTI_AGENT_FULL

    @property
    def enforces_gates(self) -> bool:
        """Whether the gates decide this condition's verdict.

        False for exactly one condition, by design: it is the control that
        measures what the gates reject.
        """
        return self is not ConditionName.SINGLE_AGENT_UNGATED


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
    gpu_tier: str | None = None
    """Tier name to force every submission onto; ``None`` lets the pipeline pick."""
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
    if chosen in (ConditionName.SINGLE_AGENT, ConditionName.SINGLE_AGENT_UNGATED):
        return SingleAgent(chosen)
    return MultiAgent(chosen)


ALL_CONDITIONS: tuple[ConditionName, ...] = tuple(ConditionName)

__all__ = [
    "ALL_CONDITIONS",
    "Condition",
    "ConditionName",
    "ConditionRequest",
    "build",
]
