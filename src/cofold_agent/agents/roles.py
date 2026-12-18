"""The three roles: prompt assembly and typed replies.

Each role is a prompt file, a context builder, and a response schema. Keeping
them here rather than inside the state machine means the machine stays about
control flow, and it means the playbook can be removed for the ablation by not
loading one file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..llm.base import LLMClient, Message, StructuredResult
from .actions import PlannerDecision, VerifierCritique
from .budget import Budget, BudgetStatus, Spend
from .gates import GateResult, GateThresholds

PROMPT_DIR = Path(__file__).resolve().parents[3] / "prompts"
PLAYBOOK = "biophysics_playbook.md"


def load_prompt(name: str, *, directory: Path | None = None) -> str:
    path = (directory or PROMPT_DIR) / name
    return path.read_text() if path.is_file() else ""


@dataclass(frozen=True, slots=True)
class Prompts:
    """The text each role is given. ``playbook`` is empty in the ablation."""

    planner: str
    executor: str
    verifier: str
    playbook: str = ""

    @classmethod
    def load(cls, *, use_playbook: bool = True, directory: Path | None = None) -> Prompts:
        return cls(
            planner=load_prompt("planner.md", directory=directory),
            executor=load_prompt("executor.md", directory=directory),
            verifier=load_prompt("verifier.md", directory=directory),
            playbook=load_prompt(PLAYBOOK, directory=directory) if use_playbook else "",
        )

    @property
    def has_playbook(self) -> bool:
        return bool(self.playbook.strip())


def _block(title: str, body: object) -> str:
    if isinstance(body, str):
        rendered = body
    else:
        rendered = json.dumps(body, indent=2, default=str)
    return f"## {title}\n{rendered}"


def budget_summary(budget: Budget, spend: Spend, status: BudgetStatus) -> str:
    return (
        f"iteration {spend.iterations + 1} of at most {budget.max_iterations}; "
        f"{spend.gpu_hours:.1f}/{budget.max_gpu_hours} GPU-hours and "
        f"{spend.llm_tokens}/{budget.max_llm_tokens} tokens used. "
        f"At most {budget.max_variants_per_step} variants may be requested in one step."
        + ("" if status.allowed else f" BUDGET EXHAUSTED: {status.reason}.")
    )


def plan(
    client: LLMClient,
    prompts: Prompts,
    *,
    target: dict,
    diagnostics: list[dict],
    history: list[dict],
    gate_failures: list[str],
    budget_note: str,
    max_attempts: int = 3,
) -> StructuredResult:
    """Ask the planner for one action."""
    system = [prompts.planner]
    if prompts.has_playbook:
        system.append(prompts.playbook)

    sections = [
        _block("Target", target),
        _block("Diagnostics", diagnostics),
        _block("What has been tried", history or "Nothing yet; this is the first attempt."),
        _block(
            "Why the last attempt was rejected",
            gate_failures or "No attempt has been scored yet.",
        ),
        _block("Budget", budget_note),
    ]
    messages = [
        Message("system", "\n\n".join(system)),
        Message("user", "\n\n".join(sections) + "\n\nChoose the next action."),
    ]
    return client.structured(messages, PlannerDecision, max_attempts=max_attempts)


def verify(
    client: LLMClient,
    prompts: Prompts,
    *,
    scores: dict,
    gate_results: list[GateResult],
    thresholds: GateThresholds,
    history: list[dict],
    max_attempts: int = 3,
) -> StructuredResult:
    """Ask the verifier to critique a scored result.

    The gate verdict is given to it as a fact, not as a question: its own
    output has no verdict field, so it cannot overturn one.
    """
    verdicts = [
        {
            "chains": result.chains,
            "verdict": result.verdict.value,
            "failures": list(result.failures),
            "passed": list(result.passed),
            "warnings": list(result.warnings),
            "unmeasured": list(result.unmeasured),
        }
        for result in gate_results
    ]
    sections = [
        _block("Scores", scores),
        _block("Gate verdicts (already decided; you cannot change them)", verdicts),
        _block("Thresholds applied", thresholds.model_dump(mode="json")),
        _block("What has been tried", history or "This is the first attempt."),
    ]
    messages = [
        Message("system", prompts.verifier),
        Message(
            "user",
            "\n\n".join(sections)
            + "\n\nCritique this result. Name any artifact the gates did not measure.",
        ),
    ]
    return client.structured(messages, VerifierCritique, max_attempts=max_attempts)
