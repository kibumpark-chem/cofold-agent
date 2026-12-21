"""The state machine.

    INSPECT -> PLAN -> EXECUTE -> SCORE -> VERIFY -> {ACCEPT | PLAN | ESCALATE}

Deliberately small and readable, because this is the part a reviewer has to be
able to follow to trust the result. The biology lives in the tools, the
judgement lives in the gates, and this file is only control flow: ask, do,
measure, judge, decide whether to go round again.

Three rules it enforces that the roles cannot override:

* the budget is checked before every iteration, and exhausting it ends the run
  rather than being reported after the spend;
* acceptance comes from :mod:`cofold_agent.agents.gates`, never from the
  verifier's prose;
* a planner that returns something unparseable costs an iteration, not the run.

Execution is injected as a callable so the machine can be driven in replay with
no cluster at all, which is what makes the whole thing testable.
"""

from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from ..llm.base import LLMClient, StructuredCallError
from ..scoring.aggregate import ScoreReport
from ..tools import ToolContext
from . import roles
from .actions import Accept, Action, Escalate, cap_variants, variants_requested
from .budget import Budget, Spend, cap_fan_out, check
from .gates import CropBaseline, GateInput, GateThresholds, SeedObservation, Verdict, evaluate
from .roles import Prompts
from .state import Attempt, RunOutcome, RunState, Stage
from .trajectory import EventKind, TrajectoryLog


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """What an executor hands back for one action."""

    prediction_name: str = ""
    report: ScoreReport | None = None
    seeds: tuple[SeedObservation, ...] = ()
    cropped_chains: dict[str, int] | None = None
    gpu_hours: float = 0.0
    error: str = ""
    n_variants: int = 1

    @property
    def ok(self) -> bool:
        return not self.error and self.report is not None


Executor = Callable[[Action, RunState, ToolContext], "ExecutionResult | Awaitable[ExecutionResult]"]
"""Runs one action. May be synchronous or a coroutine function; both are accepted."""


async def _call(func, *args):
    """Await a coroutine function, or run a blocking one off the event loop.

    Both forms are supported so an executor can be a plain function in tests
    and a coroutine in a harness running several targets at once, without the
    machine caring which it was handed.
    """
    result = func(*args)
    return await result if inspect.isawaitable(result) else result


class CofoldMachine:
    """Drives one target to a verdict."""

    def __init__(
        self,
        client: LLMClient,
        executor: Executor,
        context: ToolContext,
        *,
        prompts: Prompts | None = None,
        use_playbook: bool = True,
        log_prompts: bool = False,
    ) -> None:
        self.client = client
        self.executor = executor
        self.context = context
        self.prompts = prompts or Prompts.load(use_playbook=use_playbook)
        self.log_prompts = log_prompts
        """Record prompt and response text, not only hashes. Off by default."""

    # ------------------------------------------------------------------ driving
    async def run(
        self,
        target,
        *,
        budget: Budget | None = None,
        thresholds: GateThresholds | None = None,
        diagnostics: tuple[dict, ...] = (),
        run_id: str | None = None,
        trajectory_path: Path | None = None,
    ) -> RunOutcome:
        run_id = run_id or uuid.uuid4().hex[:12]
        path = trajectory_path or (
            self.context.workspace.ensure_dir("trajectories") / f"{run_id}.jsonl"
        )
        log = TrajectoryLog(path, run_id=run_id, log_prompts=self.log_prompts)
        lengths = {c.label: c.length for c in target.chains if c.kind.is_polymer}
        declared = {c.label for c in target.chains if getattr(c, "is_peptide", False)}

        state = RunState(
            run_id=run_id,
            target=target,
            budget=budget or Budget(),
            spend=Spend(),
            thresholds=thresholds
            or GateThresholds.for_chain_lengths(lengths, declared_peptides=declared),
            diagnostics=diagnostics,
        )
        log.emit(
            EventKind.RUN_STARTED,
            state=state.stage.value,
            run_id=run_id,
            target=target.name,
            provider=self.client.provider,
            model=self.client.model,
            playbook=self.prompts.has_playbook,
            regime=state.thresholds.regime.value,
            budget=state.budget.model_dump(mode="json"),
        )

        while not state.stage.is_terminal:
            state = await self._step(state, log)

        log.emit(
            EventKind.RUN_FINISHED,
            state=state.stage.value,
            iteration=state.iteration,
            stop_reason=state.stop_reason,
        )
        valid, total = log.schema_validity()
        return RunOutcome(
            run_id=run_id,
            target_name=target.name,
            stage=state.stage,
            verdict=state.attempts[-1].verdict if state.attempts else None,
            attempts=state.attempts,
            iterations=state.iteration,
            llm_tokens=state.spend.llm_tokens,
            gpu_hours=state.spend.gpu_hours,
            schema_valid_calls=valid,
            schema_total_calls=total,
            trajectory_path=str(path),
            escalation_question=state.escalation_question,
            stop_reason=state.stop_reason,
            used_playbook=self.prompts.has_playbook,
            provider=self.client.provider,
            model=self.client.model,
        )

    def run_sync(self, *args, **kwargs) -> RunOutcome:
        """Blocking convenience wrapper, for a CLI or a single-target script.

        If a loop is already running in this thread, the run is handed to a
        worker thread rather than failing: callers of a sync API should not
        have to know whether their caller was async.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.run(*args, **kwargs))

        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(self.run(*args, **kwargs))).result()

    # -------------------------------------------------------------------- a step
    async def _step(self, state: RunState, log: TrajectoryLog) -> RunState:
        status = check(state.budget, state.spend)
        log.emit(
            EventKind.BUDGET,
            state=state.stage.value,
            iteration=state.iteration,
            allowed=status.allowed,
            checks=[c.model_dump(mode="json") for c in status.checks],
        )
        if not status.allowed:
            return state.advance(Stage.BUDGET_EXHAUSTED, stop_reason=status.reason)

        decision, plan_tokens = await self._plan(state, log, status)
        state = state.model_copy(update={"spend": state.spend.plus(llm_tokens=plan_tokens)})
        if decision is None:
            return state.advance(
                Stage.FAILED, stop_reason="the planner never produced a valid action"
            )

        action = decision.action
        if isinstance(action, Escalate):
            return state.advance(
                Stage.ESCALATED,
                escalation_question=action.question,
                stop_reason="the planner escalated",
            )

        state, action = self._enforce_fan_out(state, log, action)
        return await self._execute_and_judge(state, log, action, decision.diagnosis)

    async def _plan(self, state: RunState, log: TrajectoryLog, status):
        started = time.monotonic()
        try:
            result = await asyncio.to_thread(
                roles.plan,
                self.client,
                self.prompts,
                target=state.target.model_dump(mode="json"),
                diagnostics=list(state.diagnostics),
                history=state.history,
                gate_failures=state.last_failures,
                budget_note=roles.budget_summary(state.budget, state.spend, status),
            )
        except StructuredCallError as exc:
            log.emit(
                EventKind.ERROR,
                state=Stage.PLAN.value,
                iteration=state.iteration,
                error=str(exc),
            )
            return None, 0

        for record in result.records:
            log.llm_call(
                role=Stage.PLAN.value,
                provider=self.client.provider,
                model=self.client.model,
                prompt=record.prompt,
                response=record.response,
                prompt_tokens=record.usage.prompt_tokens,
                completion_tokens=record.usage.completion_tokens,
                duration_s=record.duration_s,
                valid=record.valid,
                attempt=record.attempt,
                iteration=state.iteration,
                error=record.error,
            )
        _ = started
        return result.value, result.usage.total

    def _enforce_fan_out(
        self, state: RunState, log: TrajectoryLog, action: Action
    ) -> tuple[RunState, Action]:
        """Cap a single step's variant count before anything is submitted.

        Returns the action the executor should actually receive. The cap has to
        be applied to the action itself: the budget check between iterations
        runs *after* a step's jobs are submitted, so a single planner decision
        asking for a six-rung ladder with ten replicates would spend sixty
        predictions before any limit was consulted.
        """
        requested = variants_requested(action)
        verdict = cap_fan_out(state.budget, requested)
        capped = cap_variants(action, state.budget.max_variants_per_step)
        log.emit(
            EventKind.BUDGET,
            state=Stage.EXECUTE.value,
            iteration=state.iteration,
            check=verdict.model_dump(mode="json"),
            granted=variants_requested(capped),
        )
        return state, capped

    async def _execute_and_judge(
        self, state: RunState, log: TrajectoryLog, action: Action, diagnosis: str
    ) -> RunState:
        index = state.iteration + 1
        if isinstance(action, Accept):
            # Advisory only: the gates still decide, from the last scored result.
            if not state.attempts:
                return state.advance(
                    Stage.FAILED,
                    stop_reason="the planner accepted before anything had been scored",
                )
            last = state.attempts[-1]
            if last.verdict is Verdict.ACCEPT:
                return state.advance(Stage.ACCEPTED, stop_reason="gates accepted")
            return state.advance(
                Stage.ESCALATED,
                escalation_question=(
                    "The planner judged the result acceptable but the gates rejected it: "
                    + "; ".join(last.gate_failures)
                ),
                stop_reason="planner and gates disagreed",
            )

        started = time.monotonic()
        try:
            outcome = await _call(self.executor, action, state, self.context)
        except Exception as exc:  # noqa: BLE001 - an executor must not end the run
            outcome = ExecutionResult(error=f"{type(exc).__name__}: {exc}")
        log.tool_call(
            name=action.kind,
            ok=outcome.ok,
            iteration=index,
            duration_s=time.monotonic() - started,
            prediction=outcome.prediction_name,
            gpu_hours=outcome.gpu_hours,
            error=outcome.error,
        )

        spend = state.spend.plus(iterations=1, gpu_hours=outcome.gpu_hours)
        if not outcome.ok:
            attempt = Attempt(
                index=index,
                action_kind=action.kind,
                action=action,
                diagnosis=diagnosis,
                error=outcome.error or "the executor returned no scores",
                gate_failures=(outcome.error or "execution failed",),
            )
            return state.with_attempt(attempt).advance(Stage.PLAN, spend=spend)

        gate_input = GateInput(
            thresholds=state.thresholds,
            chain_lengths={c.label: c.length for c in state.target.chains},
            cropped_chains=outcome.cropped_chains or {},
            baseline=state.baseline,
            seeds=outcome.seeds,
            current_iptm=outcome.report.global_scores.iptm,
            global_has_clash=outcome.report.global_scores.has_clash,
        )
        results = evaluate(outcome.report, gate_input)
        best = max(results, key=lambda r: r.accepted) if results else None
        verdict = Verdict.ACCEPT if best and best.accepted else Verdict.REJECT
        log.emit(
            EventKind.GATE,
            state=Stage.VERIFY.value,
            iteration=index,
            verdict=verdict.value,
            regime=state.thresholds.regime.value,
            results=[r.model_dump(mode="json") for r in results],
        )

        critique, verify_tokens = await self._verify(state, log, outcome.report, results, index)
        spend = spend.plus(llm_tokens=verify_tokens)
        pair = outcome.report.pairs[0] if outcome.report.pairs else None
        attempt = Attempt(
            index=index,
            action_kind=action.kind,
            action=action,
            diagnosis=diagnosis,
            prediction_name=outcome.prediction_name,
            verdict=verdict,
            gate_failures=best.failures if best else ("nothing was scored",),
            gate_flags=tuple(f.value for f in (best.flags if best else ())),
            critique=critique.critique if critique else "",
            suspected_artifact=critique.suspected_artifact if critique else "",
            iptm=pair.iptm if pair else None,
            ipsae=pair.ipsae if pair else None,
            ilis=pair.ilis if pair else None,
            clia=pair.clia if pair else None,
            buried_area_A2=pair.buried_area_A2 if pair else None,
            n_clashes=pair.n_clashes if pair else None,
            contact_persistence=pair.contact_persistence if pair else None,
            n_persistent_contacts=pair.n_persistent_contacts if pair else None,
            dockq=pair.dockq if pair else None,
            irmsd=pair.irmsd if pair else None,
        )
        state = state.with_attempt(attempt).advance(
            Stage.VERIFY,
            spend=spend,
            last_gate_results=results,
            baseline=_update_baseline(state, outcome, index),
        )

        if verdict is Verdict.ACCEPT:
            return state.advance(Stage.ACCEPTED, stop_reason="gates accepted")
        if critique is not None and critique.recommend_escalation:
            return state.advance(
                Stage.ESCALATED,
                escalation_question=critique.escalation_question or critique.suspected_artifact,
                stop_reason="the verifier recommended escalation",
            )
        return state.advance(Stage.PLAN)

    async def _verify(self, state, log, report, results, iteration):
        try:
            result = await asyncio.to_thread(
                roles.verify,
                self.client,
                self.prompts,
                scores=report.model_dump(mode="json"),
                gate_results=list(results),
                thresholds=state.thresholds,
                history=state.history,
            )
        except StructuredCallError as exc:
            # A verifier that cannot produce a critique does not block the run:
            # the gates have already decided, and their verdict is the one that
            # counts.
            log.emit(EventKind.ERROR, state=Stage.VERIFY.value, iteration=iteration, error=str(exc))
            return None, 0
        for record in result.records:
            log.llm_call(
                role=Stage.VERIFY.value,
                provider=self.client.provider,
                model=self.client.model,
                prompt=record.prompt,
                response=record.response,
                prompt_tokens=record.usage.prompt_tokens,
                completion_tokens=record.usage.completion_tokens,
                duration_s=record.duration_s,
                valid=record.valid,
                attempt=record.attempt,
                iteration=iteration,
                error=record.error,
            )
        return result.value, result.usage.total


def _update_baseline(state: RunState, outcome: ExecutionResult, index: int) -> CropBaseline | None:
    """Remember the best credible interface, so later crops can be judged.

    Only an interface with real contacts becomes a baseline. A failed attempt
    must not become the thing a later crop is measured against, or every crop
    after a bad start would look like an amputation.
    """
    if outcome.report is None or not outcome.report.pairs:
        return state.baseline
    pair = outcome.report.pairs[0]
    clia = pair.clia or 0
    if state.baseline is not None and clia <= state.baseline.clia:
        return state.baseline
    if clia < state.thresholds.baseline_min_clia:
        return state.baseline
    # Only confidently placed residues count: a crop that removes residues the
    # model was never sure about has not removed evidence of anything.
    confident = dict(pair.high_plddt_interface_residues) or dict(pair.interface_residues)
    return CropBaseline(
        attempt=index,
        clia=clia,
        iptm=outcome.report.global_scores.iptm,
        high_plddt_interface_residues=confident,
    )
