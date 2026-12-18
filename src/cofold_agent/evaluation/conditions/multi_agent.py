"""`multi_agent_no_playbook` and `multi_agent_full`.

One class for both, because they differ in exactly one thing: whether
``prompts/biophysics_playbook.md`` is loaded. Keeping them as one
implementation is what makes the ablation an ablation -- there is no second
code path for the difference to hide in.
"""

from __future__ import annotations

from ...agents.machine import CofoldMachine
from ...agents.roles import Prompts
from ...agents.state import RunOutcome
from . import Condition, ConditionName, ConditionRequest


class MultiAgent(Condition):
    def __init__(self, name: ConditionName = ConditionName.MULTI_AGENT_FULL) -> None:
        self.name = name

    async def run(self, request: ConditionRequest) -> RunOutcome:
        if request.client is None:
            raise ValueError(f"{self.name.value} needs an LLM client")

        machine = CofoldMachine(
            request.client,
            request.executor,
            request.context,
            prompts=Prompts.load(use_playbook=self.name.uses_playbook),
        )
        return await machine.run(
            request.target.to_target_spec(),
            budget=request.budget,
            thresholds=request.thresholds,
            diagnostics=tuple(request.extra.get("diagnostics", ())),
            run_id=f"{request.target.id}__{self.name.value}",
        )
