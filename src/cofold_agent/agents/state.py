"""Run state. Frozen, so every transition produces a new value.

Immutability is not ceremony here: the trajectory is the record of what
happened, and state that can be mutated in place is state whose history cannot
be trusted. Each step returns a new :class:`RunState`, and the sequence of them
*is* the run.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from ..types import TargetSpec
from .actions import Action
from .budget import Budget, Spend
from .gates import CropBaseline, GateResult, GateThresholds, Verdict


class Stage(str, Enum):
    """Where the machine is."""

    INSPECT = "inspect"
    PLAN = "plan"
    EXECUTE = "execute"
    WAIT = "wait"
    SCORE = "score"
    VERIFY = "verify"
    ACCEPTED = "accepted"
    ESCALATED = "escalated"
    BUDGET_EXHAUSTED = "budget_exhausted"
    FAILED = "failed"

    @property
    def is_terminal(self) -> bool:
        return self in (
            Stage.ACCEPTED,
            Stage.ESCALATED,
            Stage.BUDGET_EXHAUSTED,
            Stage.FAILED,
        )


class Attempt(BaseModel):
    """One pass through plan → execute → score → verify."""

    model_config = ConfigDict(frozen=True)

    index: int
    action_kind: str
    action: Action | None = None
    diagnosis: str = ""
    prediction_name: str = ""
    verdict: Verdict | None = None
    gate_failures: tuple[str, ...] = ()
    gate_flags: tuple[str, ...] = ()
    critique: str = ""
    suspected_artifact: str = ""
    iptm: float | None = None
    ipsae: float | None = None
    ilis: float | None = None
    clia: int | None = None
    buried_area_A2: float | None = None
    n_clashes: int | None = None
    contact_persistence: float | None = None
    n_persistent_contacts: int | None = None
    dockq: float | None = None
    irmsd: float | None = None
    error: str = ""

    def summary(self) -> dict:
        """What the planner is shown about this attempt."""
        return {
            "attempt": self.index,
            "action": self.action_kind,
            "diagnosis": self.diagnosis,
            "verdict": self.verdict.value if self.verdict else None,
            "why_rejected": list(self.gate_failures),
            "flags": list(self.gate_flags),
            "ipTM": self.iptm,
            "ipSAE2": self.ipsae,
            "iLIS": self.ilis,
            "cLIA": self.clia,
            "buried_area_A2": self.buried_area_A2,
            "DockQ": self.dockq,
            "error": self.error,
        }


class RunState(BaseModel):
    """Everything the machine knows. Replaced, never mutated."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    target: TargetSpec
    stage: Stage = Stage.INSPECT
    budget: Budget = Field(default_factory=Budget)
    spend: Spend = Field(default_factory=Spend)
    thresholds: GateThresholds = Field(default_factory=GateThresholds)
    attempts: tuple[Attempt, ...] = ()
    diagnostics: tuple[dict, ...] = ()
    baseline: CropBaseline | None = None
    """The best credible interface seen so far, for judging later crops."""
    last_gate_results: tuple[GateResult, ...] = ()
    escalation_question: str = ""
    stop_reason: str = ""

    @property
    def iteration(self) -> int:
        return len(self.attempts)

    @property
    def history(self) -> list[dict]:
        return [attempt.summary() for attempt in self.attempts]

    @property
    def last_failures(self) -> list[str]:
        return list(self.attempts[-1].gate_failures) if self.attempts else []

    def tried_kinds(self) -> set[str]:
        return {attempt.action_kind for attempt in self.attempts}

    def with_attempt(self, attempt: Attempt) -> RunState:
        return self.model_copy(update={"attempts": (*self.attempts, attempt)})

    def advance(self, stage: Stage, **updates) -> RunState:
        return self.model_copy(update={"stage": stage, **updates})


class RunOutcome(BaseModel):
    """What a finished run reports."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    target_name: str
    stage: Stage
    verdict: Verdict | None = None
    attempts: tuple[Attempt, ...] = ()
    iterations: int = 0
    llm_tokens: int = 0
    gpu_hours: float = 0.0
    schema_valid_calls: int = 0
    schema_total_calls: int = 0
    trajectory_path: str = ""
    escalation_question: str = ""
    stop_reason: str = ""
    used_playbook: bool = True
    gates_enforced: bool = True
    self_accepted: bool = False
    """The model declared the run done and no gate had to agree.

    True only in the ungated control condition. It is recorded rather than
    inferred, so a reader can separate "the gates accepted this" from "the
    model accepted this" -- which is the whole measurement that condition
    exists for.
    """
    provider: str = ""
    model: str = ""

    @property
    def accepted(self) -> bool:
        return self.stage is Stage.ACCEPTED

    @property
    def gate_verdict(self) -> Verdict | None:
        """What the gates said, whoever decided the run's outcome."""
        for attempt in reversed(self.attempts):
            if attempt.verdict is not None:
                return attempt.verdict
        return None

    @property
    def accepted_against_gates(self) -> bool:
        """Accepted although the gates rejected the evidence.

        The Goodhart measurement: in the ungated condition this counts the runs
        a code-enforced verdict would have refused.
        """
        return self.self_accepted and self.gate_verdict is not Verdict.ACCEPT

    @property
    def schema_validity(self) -> float:
        return self.schema_valid_calls / self.schema_total_calls if self.schema_total_calls else 1.0
