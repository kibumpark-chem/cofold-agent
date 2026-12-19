"""`single_agent` and `single_agent_ungated` — one model, the same tools, no roles.

One class for both, because they differ in exactly one thing: whether the
model's own ``Accept`` settles the verdict. Keeping them as one implementation
is what makes the gate ablation an ablation.

``single_agent`` isolates what the *roles* contribute. It has the same action
space, the same tools, the same inspection diagnostics and the same gates as
the multi-agent conditions; what it does not have is a separate planner and
verifier, nor a critique step between attempts. If multi-agent does no better
than this, the extra structure is costing tokens for nothing.

``single_agent_ungated`` removes the gates from the decision as well. The
scores, the flags and DockQ are still computed in full — it is the *verdict*
that changes hands, not the measurement. That is the point: a model that
declares a clashing or non-contacting interface finished is recorded as having
accepted it, so the report can measure what the gates are catching instead of
asserting it.
"""

from __future__ import annotations

from ...agents import roles
from ...agents.actions import Accept, Escalate, cap_variants, variants_requested
from ...agents.budget import Spend, cap_fan_out, check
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
    def __init__(self, name: ConditionName = ConditionName.SINGLE_AGENT) -> None:
        self.name = name

    async def run(self, request: ConditionRequest) -> RunOutcome:
        if request.client is None:
            raise ValueError(f"{self.name.value} needs an LLM client")

        prompts = Prompts(planner=SYSTEM, executor="", verifier="", playbook="")
        # The same diagnostics the multi-agent machine is given. Withholding
        # them would make the roles ablation a diagnostics ablation as well.
        diagnostics = list(request.extra.get("diagnostics", ()))
        attempts = []
        gpu_hours = 0.0
        tokens = 0
        stop = "budget exhausted"
        self_accepted = False

        while True:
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
                    diagnostics=diagnostics,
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
                self_accepted = True
                stop = "the model declared it done"
                break

            # The same per-step fan-out cap the machine applies, applied to the
            # action itself. Without it one decision can submit a whole ladder
            # times its replicates before any budget check is consulted again.
            cap_fan_out(request.budget, variants_requested(action))
            action = cap_variants(action, request.budget.max_variants_per_step)

            outcome = request.executor(action, None, request.context)
            if not isinstance(outcome, ExecutionResult):
                outcome = await outcome
            gpu_hours += outcome.gpu_hours
            attempt = judge(request, outcome, len(attempts) + 1)
            attempts.append(attempt.model_copy(update={"action_kind": action.kind}))
            if attempt.verdict is Verdict.ACCEPT:
                stop = "gates accepted"
                break

        result = finish(
            request,
            self.name.value,
            attempts,
            gpu_hours=gpu_hours,
            stop_reason=stop,
            self_accepted=self_accepted and not self.name.enforces_gates,
        )
        return result.model_copy(update={"llm_tokens": tokens})
