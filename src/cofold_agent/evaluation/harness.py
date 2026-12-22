"""The harness: run every condition over every target, in LIVE or REPLAY.

Identical inputs, identical gates, one executor shared by all five conditions.
What varies between conditions is who decides what to run — nothing else — so a
difference in the report is attributable to that and not to the plumbing.

REPLAY serves tool outcomes from recorded cassettes, which is what makes the
comparison affordable: five conditions over eleven targets is a lot of GPU-hours
to spend every time someone wants to check a number.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from ..adapters.af3fasta import Af3Fasta
from ..agents.budget import Budget
from ..agents.gates import GateThresholds, Verdict
from ..agents.machine import ExecutionResult
from ..agents.state import RunOutcome, Stage
from ..config import DEFAULT_MIN_POLL_INTERVAL_S
from ..errors import CofoldError, InvalidInputError, MissingDependencyError
from ..llm.base import LLMClient
from ..runmode import RunMode
from ..scoring.aggregate import ScoreReport
from ..tools import ToolContext
from .conditions import ALL_CONDITIONS, ConditionName, ConditionRequest, build
from .manifest import Manifest, ManifestTarget, load_manifest
from .metrics import ReliabilityMetrics, is_goodhart_opportunity
from .replay import CassetteStore

Executor = Callable[..., ExecutionResult]


@dataclass
class RunRecord:
    """One (target, condition) outcome plus what it cost."""

    target: str
    target_class: str
    condition: str
    expected_interaction: bool
    outcome: RunOutcome
    wall_clock_s: float
    reliability: ReliabilityMetrics
    report: ScoreReport | None = None
    reference_unavailable: str = ""
    error: str = ""

    @property
    def accepted(self) -> bool:
        return self.outcome.stage.value == "accepted"

    @property
    def false_positive(self) -> bool:
        """Accepted a pair with no reported interaction."""
        return self.accepted and not self.expected_interaction

    @property
    def attempt_failures(self) -> list[tuple[int, str, str]]:
        """``(index, action, error)`` for every attempt that failed.

        Not just the last one. A condition that walks a fixed plan can fail
        attempt 3 on a missing dependency and attempt 4 on a dead GPU, and
        reporting only the final error hides the half that was diagnostic --
        which is exactly what happened to ortholog curation, whose real error
        sat behind a node failure for a day.
        """
        return [(a.index, a.action_kind, a.error) for a in self.outcome.attempts if a.error]

    @property
    def failure(self) -> str:
        """Why this run produced nothing, or an empty string if it ran.

        `error` holds an exception the sweep caught; an attempt's own `error`
        holds the typed tool failure, which is the usual case and the one that
        used to be invisible -- a run that never reached the GPU looked exactly
        like one that ran and scored badly.
        """
        if self.error:
            return self.error
        return next((a.error for a in reversed(self.outcome.attempts) if a.error), "")

    @property
    def best_pair(self):
        """The scores to report for this run.

        Taken from the last scored attempt rather than from a stored
        `ScoreReport`: the conditions hand back outcomes, not reports, and the
        attempt already carries exactly the quantities the report prints.
        """
        if self.report and self.report.pairs:
            return self.report.pairs[0]
        scored = [a for a in self.outcome.attempts if a.verdict is not None]
        return scored[-1] if scored else None


class HarnessSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    mode: RunMode = RunMode.REPLAY
    conditions: tuple[ConditionName, ...] = ALL_CONDITIONS
    budget: Budget = Field(default_factory=Budget)
    thresholds: GateThresholds | None = None
    """``None`` picks a regime per target from its chain lengths."""
    target_ids: tuple[str, ...] = ()
    """Empty runs every target."""
    cassette_dir: Path | None = None
    references_dir: Path | None = None
    max_concurrency: int = Field(default=4, ge=1, le=32)
    live_out_dir: str = "runs"
    """Workspace-relative directory a live sweep writes predictions into."""
    gpu_tier: str | None = None
    """Force every submission onto one tier, by name from the site config.

    ``None`` lets the pipeline choose, which picks the smallest tier a target
    fits. That is the right default for one-off work and the wrong one for a
    benchmark: a site may put its small tier on a test partition, and tier
    choice varying with target size confounds the wall-clock comparison.
    """
    inspect_targets: bool = True
    """Run ``inspect_target_and_msa`` once per target and share its diagnostics.

    Once per *target*, not once per condition: every condition that sees
    diagnostics must see the same ones, or the ablation measures the inspection
    rather than the thing being compared.
    """


@dataclass
class HarnessResult:
    settings: HarnessSettings
    manifest_source: str
    records: list[RunRecord] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    synthetic_cassettes: bool = False

    @property
    def mode(self) -> RunMode:
        return self.settings.mode

    def for_condition(self, condition: str) -> list[RunRecord]:
        return [r for r in self.records if r.condition == condition]

    def conditions(self) -> list[str]:
        return list(dict.fromkeys(r.condition for r in self.records))


def thresholds_for(target: ManifestTarget, settings: HarnessSettings) -> GateThresholds:
    if settings.thresholds is not None:
        return settings.thresholds
    return GateThresholds.for_chain_lengths(
        {chain.label: chain.length for chain in target.chains},
        declared_peptides={c.label for c in target.chains if c.is_peptide},
    )


def require_live_prerequisites(context: ToolContext) -> None:
    """Refuse a live sweep that cannot submit, before anything is attempted.

    Checked here rather than at the first submission so the failure arrives in
    one message at the start, not as one error per target an hour in.
    """
    missing: list[str] = []
    config = context.config
    # The trap this closes: the harness mode and the tool-layer run mode are
    # two different switches. A sweep started with --mode live but a DRY_RUN
    # tool context writes its AF3 input, then refuses to submit it, once per
    # target -- an error that looks like a scheduler problem and is not.
    if not context.run_mode.may_submit:
        missing.append(
            f"the tool run mode is {context.run_mode.value}, which may not submit; "
            f"pass --run-mode live or set COFOLD_RUN_MODE=live"
        )
    repo = config.paths.af3_repo if config else None
    if repo is None:
        missing.append("paths.af3_repo is not set in the cluster config")
    elif not Path(repo).is_dir():
        missing.append(f"paths.af3_repo does not exist: {repo}")
    if config is None or config.paths.af3_config is None:
        missing.append("paths.af3_config is not set, so no GPU tier can be resolved")
    try:
        context.workspace.root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        missing.append(f"the workspace is not writable: {exc}")
    if repo is not None and Path(repo).is_dir():
        try:
            Af3Fasta(Path(repo), config.paths.af3_config if config else None).command()
        except CofoldError as exc:
            missing.append(f"the af3 entry point is unusable: {exc.message}")
    if missing:
        raise MissingDependencyError(
            "a live run cannot start: " + "; ".join(missing),
            missing=missing,
            hint="run `cofold config` to see what the cluster config resolves to",
        )


def live_executor(
    target: ManifestTarget,
    settings: HarnessSettings,
    context: ToolContext,
    manifest: Manifest,
) -> Executor:
    """A `LiveExecutor` bound to one target."""
    from .live import LiveExecutor  # noqa: PLC0415 - keeps the import off the replay path

    config = context.config
    return LiveExecutor(
        context=context,
        target=target,
        out_dir=context.workspace.ensure_dir(settings.live_out_dir),
        gpu_tier=settings.gpu_tier,
        seeds=manifest.seeds_for(target),
        samples=manifest.samples_for(target),
        references_dir=settings.references_dir,
        shared_cache_dir=config.paths.default_msa_cache if config else None,
        poll_interval_s=(
            config.scheduler.min_poll_interval_s if config else DEFAULT_MIN_POLL_INTERVAL_S
        ),
        max_wait_s=settings.budget.max_wall_clock_s,
    )


def inspect_diagnostics(target: ManifestTarget, context: ToolContext) -> tuple[dict, ...]:
    """The diagnostics every LLM condition is given for this target.

    Inspection is advisory, so a failure here is not a failed run: an absent
    MSA cache or a sequence that has not been fetched yields no diagnostics and
    the conditions plan without them. What matters for the comparison is that
    whatever comes back is the same for all of them.
    """
    from ..tools import run_tool  # noqa: PLC0415 - avoids a cycle at import time

    try:
        spec = target.to_target_spec()
    except CofoldError:
        return ()
    result = run_tool(
        "inspect_target_and_msa",
        {"target": spec.model_dump(mode="json")},
        context,
    )
    if not result.ok or result.data is None:
        return ()
    return tuple(d.model_dump(mode="json") for d in result.data.diagnostics)


def replay_executor(store: CassetteStore, target_id: str, condition: str) -> Executor:
    """An executor that serves recorded outcomes instead of running anything.

    The target is bound here rather than read from the state, because the
    non-agent conditions have no state object to read it from.
    """

    def execute(action, state, context) -> ExecutionResult:
        target = getattr(getattr(state, "target", None), "name", None) or target_id
        step = getattr(action, "kind", "run_default")
        if not store.has(target, condition, step):
            return ExecutionResult(error=f"no recorded outcome for {target}/{condition}/{step}")
        document = store.read(target, condition, step)
        report = ScoreReport.model_validate(document["report"]) if document.get("report") else None
        return ExecutionResult(
            prediction_name=document.get("prediction_name", f"{target}__{step}"),
            report=report,
            gpu_hours=float(document.get("gpu_hours", 0.0)),
            cropped_chains=document.get("cropped_chains"),
            error=document.get("error", ""),
        )

    return execute


async def run_one(
    target: ManifestTarget,
    condition_name: ConditionName,
    *,
    settings: HarnessSettings,
    context: ToolContext,
    executor: Executor,
    client: LLMClient | None,
    manifest: Manifest,
    diagnostics: tuple[dict, ...] = (),
) -> RunRecord:
    """One condition on one target."""
    started = time.monotonic()
    condition = build(condition_name)
    request = ConditionRequest(
        target=target,
        context=context,
        budget=settings.budget,
        thresholds=thresholds_for(target, settings),
        executor=executor,
        client=client if condition_name.uses_llm else None,
        seeds=manifest.seeds_for(target),
        samples=manifest.samples_for(target),
        references_dir=settings.references_dir,
        gpu_tier=settings.gpu_tier,
        extra={"diagnostics": diagnostics},
    )

    error = ""
    try:
        outcome = await condition.run(request)
    except Exception as exc:  # noqa: BLE001 - one failure must not end the sweep
        error = f"{type(exc).__name__}: {exc}"
        outcome = RunOutcome(
            run_id=f"{target.id}__{condition_name.value}",
            target_name=target.id,
            stage=Stage.FAILED,
            stop_reason=error,
        )

    elapsed = time.monotonic() - started
    attempts = outcome.attempts
    opportunities = sum(1 for a in attempts if is_goodhart_opportunity(a.iptm))
    rejections = sum(
        1 for a in attempts if is_goodhart_opportunity(a.iptm) and a.verdict is Verdict.REJECT
    )
    reliability = ReliabilityMetrics(
        schema_valid_calls=outcome.schema_valid_calls,
        schema_total_calls=outcome.schema_total_calls,
        llm_tokens=outcome.llm_tokens,
        gpu_hours=outcome.gpu_hours,
        wall_clock_s=elapsed,
        scheduler_failures=sum(1 for a in attempts if a.error),
        scheduler_recovered=sum(
            1 for a, nxt in zip(attempts, attempts[1:], strict=False) if a.error and not nxt.error
        ),
        goodhart_opportunities=opportunities,
        goodhart_rejections=rejections,
    )

    return RunRecord(
        target=target.id,
        target_class=target.target_class.value,
        condition=condition_name.value,
        expected_interaction=target.expected_interaction,
        outcome=outcome,
        wall_clock_s=elapsed,
        reliability=reliability,
        reference_unavailable=target.unavailable_reason(settings.references_dir),
        error=error,
    )


async def run_harness(
    *,
    settings: HarnessSettings,
    context: ToolContext,
    manifest: Manifest | None = None,
    executor: Executor | None = None,
    client: LLMClient | None = None,
) -> HarnessResult:
    """Run the requested conditions over the requested targets."""
    manifest = manifest or load_manifest()
    if settings.mode is RunMode.REPLAY and executor is None and settings.cassette_dir is None:
        raise InvalidInputError("replay mode needs either a cassette_dir or an explicit executor")

    targets = (
        [manifest.by_id(tid) for tid in settings.target_ids]
        if settings.target_ids
        else list(manifest.targets)
    )
    store = CassetteStore(settings.cassette_dir) if settings.cassette_dir else None
    result = HarnessResult(
        settings=settings,
        manifest_source=str(manifest.source or "<memory>"),
        synthetic_cassettes=bool(store and store.any_synthetic()),
    )

    semaphore = asyncio.Semaphore(settings.max_concurrency)
    live = settings.mode.may_submit
    if live and executor is None:
        # Only when this function is the one building the executor. A caller
        # supplying its own knows how it reaches the cluster, if it does at all.
        require_live_prerequisites(context)
    needs_diagnostics = settings.inspect_targets and any(c.uses_llm for c in settings.conditions)
    diagnostics = {
        target.id: (inspect_diagnostics(target, context) if needs_diagnostics else ())
        for target in targets
    }

    async def guarded(target: ManifestTarget, condition: ConditionName) -> RunRecord:
        async with semaphore:
            # A live run never silently serves a cassette. The whole point of
            # --mode live is that the numbers come from the cluster, and a
            # fixture that quietly stood in for a job would be the worst kind
            # of wrong: plausible, reproducible and meaningless.
            chosen = executor or (
                live_executor(target, settings, context, manifest)
                if live
                else (replay_executor(store, target.id, condition.value) if store else None)
            )
            if chosen is None:
                raise InvalidInputError("no executor available for this run")
            return await run_one(
                target,
                condition,
                settings=settings,
                context=context,
                executor=chosen,
                client=client,
                manifest=manifest,
                diagnostics=diagnostics[target.id],
            )

    tasks = [guarded(target, condition) for target in targets for condition in settings.conditions]
    result.records = list(await asyncio.gather(*tasks))
    return result
