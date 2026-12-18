"""`single_agent` — one model, the same tools, no role separation.

This isolates what the *roles* contribute. It has the same action space, the
same tools and the same gates; what it does not have is a separate planner and
verifier, nor a critique step between attempts. If multi-agent does no better
than this, the extra structure is costing tokens for nothing.
"""

from __future__ import annotations

from ...agents import roles
from ...agents.actions import Accept, Escalate
from ...agents.budget import check
from ...agents.gates import Verdict
from ...agents.machine import ExecutionResult
from ...agents.roles import Prompts
from ...agents.state import RunOutcome
from ...llm.base import StructuredCallError
from . import Condition, ConditionName, ConditionRequest
from ._shared import finish, judge

SYSTEM = """\
You are a structural biologist running protein complex predictions. You both
choose what to run and judge the result yourself. Reply with one action from
the schema each turn.
"""


class SingleAgent(Condition):
    name = ConditionName.SINGLE_AGENT

    async def run(self, request: ConditionRequest) -> RunOutcome:
        if request.client is None:
            raise ValueError("single_agent needs an LLM client")

        prompts = Prompts(planner=SYSTEM, executor="", verifier="", playbook="")
        attempts = []
        gpu_hours = 0.0
        tokens = 0
        stop = "budget exhausted"

        while True:
            from ...agents.budget import Spend

            status = check(
                request.budget,
                Spend(iterations=len(attempts), gpu_hours=gpu_hours, llm_tokens=tokens),
            )
            if not status.allowed:
                stop = status.reason
                break

            try:
                result = roles.plan(
                    request.client,
                    prompts,
                    target={"id": request.target.id, "chains": list(request.target.chain_labels)},
                    diagnostics=[],
                    history=[a.summary() for a in attempts],
                    gate_failures=list(attempts[-1].gate_failures) if attempts else [],
                    budget_note=roles.budget_summary(
                        request.budget,
                        Spend(iterations=len(attempts), gpu_hours=gpu_hours),
                        status,
                    ),
                )
            except StructuredCallError as exc:
                stop = f"the model never produced a valid action: {exc}"
                break
            tokens += result.usage.total
            action = result.value.action

            if isinstance(action, Escalate):
                stop = "the model escalated"
                break
            if isinstance(action, Accept):
                stop = "the model declared it done"
                break

            outcome = request.executor(action, None, request.context)
            if not isinstance(outcome, ExecutionResult):
                outcome = await outcome
            gpu_hours += outcome.gpu_hours
            attempt = judge(request, outcome, len(attempts) + 1)
            attempts.append(attempt.model_copy(update={"action_kind": action.kind}))
            if attempt.verdict is Verdict.ACCEPT:
                stop = "gates accepted"
                break

        result = finish(request, self.name.value, attempts, gpu_hours=gpu_hours, stop_reason=stop)
        return result.model_copy(update={"llm_tokens": tokens})
