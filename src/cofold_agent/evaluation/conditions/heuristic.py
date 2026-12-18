"""`heuristic` — fixed rules, no language model.

The condition that matters most for the honest comparison. If a short rule list
does as well as the agent, the agent is not earning its tokens, and this is
where that would show up.

The rules are deliberately the obvious ones a careful person would write:
retry once with more seeds if confidence is marginal, curate orthologs if the
MSA is deep but the pairing looks ambiguous, trim a detected disordered tail.
No diagnosis, no choosing between them on evidence -- just the order.
"""

from __future__ import annotations

from ...agents.actions import AddSeeds, CurateOrthologs, RunDefault, TrimTails
from ...agents.machine import ExecutionResult
from ...agents.state import RunOutcome
from . import Condition, ConditionName, ConditionRequest
from ._shared import finish, judge


class HeuristicPipeline(Condition):
    name = ConditionName.HEURISTIC

    async def run(self, request: ConditionRequest) -> RunOutcome:
        labels = request.target.chain_labels
        plan = [
            RunDefault(
                justification="rule 1: always start from the default prediction",
                seeds=request.seeds,
                samples=request.samples,
            ),
            AddSeeds(
                justification="rule 2: marginal confidence, so sample more",
                seeds=max(3, request.seeds + 2),
                samples=request.samples,
            ),
            CurateOrthologs(
                justification="rule 3: rebuild the pairing by species",
                chain_a=labels[0],
                chain_b=labels[1],
            ),
            TrimTails(
                justification="rule 4: drop low-coverage termini",
                trim={labels[0]: f"1-{max(1, request.target.chains[0].length)}"},
            ),
        ]

        attempts = []
        gpu_hours = 0.0
        for index, action in enumerate(plan, start=1):
            if index > request.budget.max_iterations:
                break
            outcome = request.executor(action, None, request.context)
            if not isinstance(outcome, ExecutionResult):
                outcome = await outcome
            gpu_hours += outcome.gpu_hours
            attempt = judge(request, outcome, index)
            attempts.append(attempt.model_copy(update={"action_kind": action.kind}))
            if attempt.verdict is not None and attempt.verdict.value == "ACCEPT":
                break

        return finish(
            request,
            self.name.value,
            attempts,
            gpu_hours=gpu_hours,
            stop_reason="fixed rule list exhausted"
            if len(attempts) == len(plan)
            else "a rule produced an accepted result",
        )
