"""The orchestration layer: typed actions, deterministic gates, a small machine."""

from __future__ import annotations

from .actions import ACTION_KINDS, Action, PlannerDecision, VerifierCritique
from .budget import Budget, Spend, check
from .gates import (
    CropBaseline,
    GateInput,
    GateResult,
    GateThresholds,
    Regime,
    SeedObservation,
    Verdict,
    evaluate,
    evaluate_pair,
)
from .machine import CofoldMachine, ExecutionResult
from .roles import Prompts
from .state import Attempt, RunOutcome, RunState, Stage
from .trajectory import EventKind, TrajectoryLog

__all__ = [
    "ACTION_KINDS",
    "Action",
    "Attempt",
    "Budget",
    "CofoldMachine",
    "CropBaseline",
    "EventKind",
    "ExecutionResult",
    "GateInput",
    "GateResult",
    "GateThresholds",
    "PlannerDecision",
    "Prompts",
    "Regime",
    "RunOutcome",
    "RunState",
    "SeedObservation",
    "Spend",
    "Stage",
    "TrajectoryLog",
    "Verdict",
    "VerifierCritique",
    "check",
    "evaluate",
    "evaluate_pair",
]
