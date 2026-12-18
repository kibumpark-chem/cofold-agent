"""`default_af3` — one shot, no diagnosis, no retry.

The floor every other condition has to beat. It is not a straw man: a single
well-specified AlphaFold 3 run is what most people actually do, and for an easy
target it is the right amount of work.
"""

from __future__ import annotations

from ...agents.actions import RunDefault
from ...agents.machine import ExecutionResult
from ...agents.state import RunOutcome
from . import Condition, ConditionName, ConditionRequest
from ._shared import finish, judge


class DefaultAF3(Condition):
    name = ConditionName.DEFAULT_AF3

    async def run(self, request: ConditionRequest) -> RunOutcome:
        action = RunDefault(
            justification="single-shot baseline",
            seeds=request.seeds,
            samples=request.samples,
        )
        outcome = request.executor(action, None, request.context)
        if not isinstance(outcome, ExecutionResult):
            outcome = await outcome
        attempt = judge(request, outcome, 1)
        return finish(
            request,
            self.name.value,
            [attempt],
            gpu_hours=outcome.gpu_hours,
            stop_reason="single shot; no retry by design",
        )
