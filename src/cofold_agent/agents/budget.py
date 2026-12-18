"""Budgets. Checked before every action, recorded whether or not they bind.

An agent that can submit GPU jobs can spend an allocation without anyone
noticing until it is gone. Four limits, all enforced before the spend rather
than reported after it, plus a per-step fan-out cap because one planner step
asking for a full depth ladder times replicates is dozens of jobs from a single
decision.

Every check is written to the trajectory even when it passes, so "the run
stopped because it ran out of iterations" and "the run stopped because the
planner gave up" are distinguishable afterwards.
"""

from __future__ import annotations

import time
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class BudgetKind(str, Enum):
    ITERATIONS = "iterations"
    GPU_HOURS = "gpu_hours"
    LLM_TOKENS = "llm_tokens"
    WALL_CLOCK = "wall_clock"
    FAN_OUT = "fan_out"


class Budget(BaseModel):
    """What a run may spend."""

    model_config = ConfigDict(frozen=True)

    max_iterations: int = Field(default=6, ge=1, le=100)
    max_gpu_hours: float = Field(default=24.0, gt=0)
    max_llm_tokens: int = Field(default=500_000, ge=1)
    max_wall_clock_s: float = Field(default=86_400.0, gt=0)
    max_variants_per_step: int = Field(default=6, ge=1, le=50)
    """Fan-out cap for a single planner step, e.g. PerturbMsa variants."""


class Spend(BaseModel):
    """What a run has spent so far."""

    model_config = ConfigDict(frozen=True)

    iterations: int = 0
    gpu_hours: float = 0.0
    llm_tokens: int = 0
    started_at: float = Field(default_factory=time.monotonic)

    def plus(self, **delta) -> Spend:
        return self.model_copy(
            update={
                "iterations": self.iterations + delta.get("iterations", 0),
                "gpu_hours": self.gpu_hours + delta.get("gpu_hours", 0.0),
                "llm_tokens": self.llm_tokens + delta.get("llm_tokens", 0),
            }
        )

    def elapsed_s(self, now: float | None = None) -> float:
        return (now if now is not None else time.monotonic()) - self.started_at


class BudgetCheck(BaseModel):
    """One check, recorded whether it passed or not."""

    model_config = ConfigDict(frozen=True)

    kind: BudgetKind
    allowed: bool
    used: float
    limit: float
    message: str = ""


class BudgetStatus(BaseModel):
    model_config = ConfigDict(frozen=True)

    allowed: bool
    checks: tuple[BudgetCheck, ...]

    @property
    def exhausted(self) -> tuple[BudgetCheck, ...]:
        return tuple(check for check in self.checks if not check.allowed)

    @property
    def reason(self) -> str:
        blocked = self.exhausted
        if not blocked:
            return ""
        return "; ".join(check.message for check in blocked)


def check(budget: Budget, spend: Spend, *, now: float | None = None) -> BudgetStatus:
    """Whether another iteration may start, and the arithmetic behind it."""
    elapsed = spend.elapsed_s(now)
    checks = (
        BudgetCheck(
            kind=BudgetKind.ITERATIONS,
            allowed=spend.iterations < budget.max_iterations,
            used=spend.iterations,
            limit=budget.max_iterations,
            message=(
                f"{spend.iterations} of {budget.max_iterations} iterations used"
                if spend.iterations >= budget.max_iterations
                else ""
            ),
        ),
        BudgetCheck(
            kind=BudgetKind.GPU_HOURS,
            allowed=spend.gpu_hours < budget.max_gpu_hours,
            used=round(spend.gpu_hours, 3),
            limit=budget.max_gpu_hours,
            message=(
                f"{spend.gpu_hours:.1f} of {budget.max_gpu_hours} GPU-hours used"
                if spend.gpu_hours >= budget.max_gpu_hours
                else ""
            ),
        ),
        BudgetCheck(
            kind=BudgetKind.LLM_TOKENS,
            allowed=spend.llm_tokens < budget.max_llm_tokens,
            used=spend.llm_tokens,
            limit=budget.max_llm_tokens,
            message=(
                f"{spend.llm_tokens} of {budget.max_llm_tokens} LLM tokens used"
                if spend.llm_tokens >= budget.max_llm_tokens
                else ""
            ),
        ),
        BudgetCheck(
            kind=BudgetKind.WALL_CLOCK,
            allowed=elapsed < budget.max_wall_clock_s,
            used=round(elapsed, 1),
            limit=budget.max_wall_clock_s,
            message=(
                f"{elapsed:.0f}s of {budget.max_wall_clock_s:.0f}s wall clock used"
                if elapsed >= budget.max_wall_clock_s
                else ""
            ),
        ),
    )
    return BudgetStatus(allowed=all(c.allowed for c in checks), checks=checks)


def cap_fan_out(budget: Budget, requested: int) -> BudgetCheck:
    """Clamp a single step's variant count.

    A planner asking for a six-rung ladder with three replicates has asked for
    eighteen GPU jobs in one decision. The cap is not a refusal: the step
    proceeds with what fits, and the trajectory records what was dropped.
    """
    allowed = requested <= budget.max_variants_per_step
    return BudgetCheck(
        kind=BudgetKind.FAN_OUT,
        allowed=allowed,
        used=requested,
        limit=budget.max_variants_per_step,
        message=(
            ""
            if allowed
            else (
                f"this step asked for {requested} variants; the per-step cap is "
                f"{budget.max_variants_per_step}, so the rest were dropped"
            )
        ),
    )
