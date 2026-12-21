"""`LiveExecutor` — the half of the harness that actually submits jobs.

Every condition hands the harness an :class:`~cofold_agent.agents.actions.Action`
and gets back an :class:`~cofold_agent.agents.machine.ExecutionResult`. In
replay that round trip reads a cassette. Here it builds an AF3 input, submits
it, waits for the scheduler, scores the structure, and reports what it cost.

Three properties this module is built around.

**A failed action is a result, not an exception.** A missing ortholog
dependency, an OOM, a prediction that never produced a model: each comes back
as an ``ExecutionResult`` carrying the reason, because a planner needs to read
it and choose something else. One target falling over must not end a sweep, so
nothing here raises past ``__call__``.

**Waiting is polite by construction.** Status comes from the pipeline's own
files first; the scheduler is only consulted through the rate limiter in
``slurm/poller.py``. The wait loop sleeps for the configured interval between
polls and never spins.

**It is testable without a cluster.** The tool layer, the clock and the sleep
are injected, so the whole decision tree — submission, polling, failure
classification, multi-variant selection, budget accounting — runs offline
against stubs in a few milliseconds.
"""

from __future__ import annotations

import asyncio
import csv
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..adapters.af3fasta import Af3Fasta, cache_key
from ..agents.actions import (
    Accept,
    Action,
    AddCofactorOrIon,
    AddSeeds,
    CurateOrthologs,
    Escalate,
    PerturbMsa,
    RunDefault,
    SliceDomains,
    Steer,
    TrimTails,
)
from ..agents.gates import SeedObservation
from ..agents.machine import ExecutionResult
from ..config import DEFAULT_MIN_POLL_INTERVAL_S
from ..errors import CofoldError
from ..scoring.aggregate import ScoreReport
from ..tools import ToolContext, run_tool
from ..types import ChainKind, ChainSpec, TargetSpec
from .manifest import ManifestTarget

TERMINAL_STATES = {"DONE", "FAILED", "STOPPED", "CANCELLED"}
RAN_STATES = {"DONE", "FAILED"}
"""Terminal states that imply the job reached a GPU, so its time is billable."""
DEFAULT_MAX_WAIT_S = 6 * 3600.0


@dataclass(frozen=True, slots=True)
class WaitOutcome:
    """How a submitted prediction ended, and what it cost on the GPU."""

    state: str
    detail: str = ""
    failure: str | None = None
    gpu_hours: float = 0.0

    @property
    def done(self) -> bool:
        return self.state == "DONE"


@dataclass
class LiveExecutor:
    """Runs one action for one target against the real pipeline.

    One instance per (target, condition): the target is bound here rather than
    read from the agent state, because the non-agent conditions have no state
    object to read it from.
    """

    context: ToolContext
    target: ManifestTarget
    out_dir: Path
    gpu_tier: str | None = None
    seeds: int = 1
    samples: int = 5
    references_dir: Path | None = None
    shared_cache_dir: Path | None = None
    """A cross-project monomer cache, offered to ``af3`` as an extra source.

    Not where this sweep's own MSAs land: ``af3`` writes those into the results
    folder's ``_pipeline/msa_cache`` and looks there first, so runs sharing an
    output directory reuse each other with no flag at all. This one is the
    optional head start from work done elsewhere.
    """
    poll_interval_s: float = DEFAULT_MIN_POLL_INTERVAL_S
    max_wait_s: float = DEFAULT_MAX_WAIT_S
    score_seeds: bool = True
    """Score one model per seed, so the multi-seed consensus gate has evidence."""
    startup_grace_polls: int = 3
    """How many polls a just-submitted prediction may stay invisible for."""

    tool: Callable[[str, dict, ToolContext], Any] = run_tool
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    clock: Callable[[], float] = time.monotonic
    submissions: list[str] = field(default_factory=list)
    """Every prediction name this executor submitted, in order. Provenance."""

    @property
    def working_cache(self) -> Path:
        """Where ``af3`` puts this sweep's searched MSAs."""
        return Af3Fasta.results_cache_dir(self.out_dir)

    def cache_for_reading(self) -> Path | None:
        """The cache to slice or perturb an existing monomer MSA out of.

        The sweep's own cache once anything has landed in it, otherwise the
        shared one. Reading from the configured shared cache alone would fail
        for the whole pilot: ``af3`` never writes there.
        """
        if Af3Fasta.is_cache_dir(self.working_cache):
            return self.working_cache
        return self.shared_cache_dir

    # ------------------------------------------------------------------ entry
    async def __call__(self, action: Action, state: Any, context: ToolContext) -> ExecutionResult:
        """Run one action. Never raises: a failure is part of the answer."""
        try:
            return await self._dispatch(action)
        except CofoldError as exc:
            return ExecutionResult(error=f"{exc.code.value}: {exc.message}")
        except Exception as exc:  # noqa: BLE001 - one action must not end the sweep
            return ExecutionResult(error=f"{type(exc).__name__}: {exc}")

    async def _dispatch(self, action: Action) -> ExecutionResult:
        if isinstance(action, RunDefault):
            return await self._plain(action.seeds, action.samples, "default")
        if isinstance(action, AddSeeds):
            return await self._plain(action.seeds, action.samples, "add_seeds")
        if isinstance(action, SliceDomains):
            return await self._sliced(action.ranges, "slice_domains")
        if isinstance(action, TrimTails):
            return await self._sliced(action.trim, "trim_tails")
        if isinstance(action, CurateOrthologs):
            return await self._curated(action)
        if isinstance(action, PerturbMsa):
            return await self._perturbed(action)
        if isinstance(action, AddCofactorOrIon):
            return await self._with_cofactor(action)
        if isinstance(action, Steer):
            return await self._steered(action)
        if isinstance(action, Accept | Escalate):
            # The machine handles these before the executor is reached; if one
            # arrives anyway, say so rather than submitting something.
            return ExecutionResult(error=f"{action.kind} is a decision, not something to run")
        return ExecutionResult(error=f"no live handler for action {action.kind!r}")

    # -------------------------------------------------------------- handlers
    async def _plain(self, seeds: int, samples: int, intervention: str) -> ExecutionResult:
        spec = self.target.to_target_spec()
        return await self._submit_wait_score(spec, intervention, seeds=seeds, samples=samples)

    async def _sliced(self, ranges: dict[str, str], intervention: str) -> ExecutionResult:
        """Chop the named chains, then predict the fragments.

        The residue map each slice returns is carried through to scoring, so
        interface residues come back in the parent numbering a reader can look
        up — a fragment's own 1..N numbering is meaningless outside this run.
        """
        spec = self.target.to_target_spec()
        cache = self.cache_for_reading()
        if cache is None:
            return ExecutionResult(
                error="slicing needs a monomer cache: nothing has been searched in this "
                "output directory yet and no shared cache is configured"
            )
        chains: list[ChainSpec] = []
        residue_maps: dict[str, list[int]] = {}
        cropped: dict[str, int] = {}
        for chain in spec.chains:
            spec_text = ranges.get(chain.label)
            if not spec_text or chain.sequence is None:
                chains.append(chain)
                continue
            result = self.tool(
                "cache_and_slice_features",
                {
                    "cache_dir": str(cache),
                    "sequence": chain.sequence,
                    "ranges": spec_text,
                    "label": f"{self.target.id}_{chain.label}",
                },
                self.context,
            )
            if not result.ok or result.data is None:
                return ExecutionResult(error=self._why(result, f"slicing {chain.label}"))
            sliced = result.data
            chains.append(chain.model_copy(update={"sequence": sliced.sequence}))
            residue_maps[chain.label] = list(sliced.residue_map)
            cropped[chain.label] = sliced.n_residues
        if not residue_maps:
            return ExecutionResult(error=f"none of {sorted(ranges)} matched a chain of this target")
        return await self._submit_wait_score(
            spec.model_copy(update={"chains": tuple(chains)}),
            intervention,
            residue_maps=residue_maps,
            cropped_chains=cropped,
        )

    async def _curated(self, action: CurateOrthologs) -> ExecutionResult:
        """Rebuild the pairing by species, then predict with the curated MSA."""
        spec = self.target.to_target_spec()
        by_label = {chain.label: chain for chain in spec.chains}
        missing = [label for label in (action.chain_a, action.chain_b) if label not in by_label]
        if missing:
            return ExecutionResult(error=f"no such chain(s) on this target: {missing}")
        accessions = {chain.label: chain.uniprot for chain in self.target.chains}

        def side(label: str) -> dict:
            chain = by_label[label]
            return {
                "uniprot_id": accessions.get(label),
                "sequence": chain.sequence,
                "label": label,
            }

        result = self.tool(
            "run_orthopair_msa",
            {
                "chain_a": side(action.chain_a),
                "chain_b": side(action.chain_b),
                "source": action.source,
                "out_dir": str(self.out_dir / "orthopair" / self.target.id),
                "append_unpaired_depth": action.append_unpaired_depth,
                "cache_dir": str(cache) if (cache := self.cache_for_reading()) else None,
            },
            self.context,
        )
        if not result.ok or result.data is None:
            # A missing mafft or an absent ortholog group is an ordinary
            # outcome here: it tells the planner to try something else.
            return ExecutionResult(error=self._why(result, "ortholog curation"))
        a3m = result.data.a3m_paths
        sources = {label: {"kind": "a3m", "unpaired_a3m": str(path)} for label, path in a3m.items()}
        return await self._submit_wait_score(spec, "curate_orthologs", msa_sources=sources)

    async def _perturbed(self, action: PerturbMsa) -> ExecutionResult:
        """Build MSA variants, predict each, and report the best.

        Every variant is submitted and scored, and all of them count against
        the GPU budget — reporting only the winner's cost would understate what
        the step spent by the number of variants it ran.
        """
        spec = self.target.to_target_spec()
        chain = next((c for c in spec.chains if c.label == action.chain), None)
        if chain is None or chain.sequence is None:
            return ExecutionResult(
                error=f"no chain {action.chain!r} with a sequence on this target"
            )
        cache = self.cache_for_reading()
        if cache is None:
            return ExecutionResult(
                error="MSA perturbation needs a monomer cache: nothing has been searched "
                "in this output directory yet and no shared cache is configured"
            )
        built = self.tool(
            "perturb_msa_afsample3",
            {
                "cache_dir": str(cache),
                # The tool reads the cached monomer by key, so the key is the
                # handle, not the sequence it was computed from.
                "cache_key": cache_key(ChainKind.PROTEIN, chain.sequence),
                "mode": action.mode,
                "mask_fraction": action.mask_fraction,
                "max_ali_ladder": list(action.max_ali_ladder),
                "n_replicates": action.n_replicates,
                "seed": action.seed,
            },
            self.context,
        )
        if not built.ok or built.data is None:
            return ExecutionResult(error=self._why(built, "MSA perturbation"))
        variants = list(built.data.variants)
        if not variants:
            return ExecutionResult(error="the perturbation produced no variants")

        best: ExecutionResult | None = None
        spent = 0.0
        errors: list[str] = []
        for index, variant in enumerate(variants, start=1):
            run = await self._submit_wait_score(
                spec,
                f"perturb_{index:02d}",
                msa_sources={action.chain: {"kind": "a3m", "unpaired_a3m": str(variant.a3m_path)}},
            )
            spent += run.gpu_hours
            if not run.ok:
                errors.append(run.error)
                continue
            if best is None or _rank(run) > _rank(best):
                best = run
        if best is None:
            detail = f"; first failure: {errors[0]}" if errors else ""
            return ExecutionResult(
                error=f"all {len(variants)} perturbation variants failed{detail}",
                gpu_hours=spent,
                n_variants=len(variants),
            )
        # The winner's report, but the whole step's cost.
        return ExecutionResult(
            prediction_name=best.prediction_name,
            report=best.report,
            seeds=best.seeds,
            cropped_chains=best.cropped_chains,
            gpu_hours=spent,
            n_variants=len(variants),
        )

    async def _with_cofactor(self, action: AddCofactorOrIon) -> ExecutionResult:
        if not (action.ccd_code or action.smiles):
            return ExecutionResult(error="a cofactor needs either a CCD code or a SMILES string")
        spec = self.target.to_target_spec()
        ligand = ChainSpec(
            kind=ChainKind.LIGAND,
            label=action.label,
            copies=action.copies,
            ccd_codes=(action.ccd_code,) if action.ccd_code else (),
            smiles=action.smiles,
        )
        return await self._submit_wait_score(
            spec.model_copy(update={"chains": (*spec.chains, ligand)}),
            "add_cofactor",
        )

    async def _steered(self, action: Steer) -> ExecutionResult:
        """Hand off to a steered sampler, or say plainly that it is not here."""
        spec = self.target.to_target_spec()
        constraints = [
            {
                "chain_a": a_chain,
                "residue_a": a_res,
                "chain_b": b_chain,
                "residue_b": b_res,
            }
            for a_chain, a_res, b_chain, b_res in action.contacts
        ]
        result = self.tool(
            "run_steered_cofold",
            {
                "backend": action.backend,
                "target": spec.model_dump(mode="json"),
                "out_dir": str(self.out_dir / "steered" / self.target.id),
                "contact_constraints": constraints,
                "seeds": self.seeds,
                "samples": self.samples,
            },
            self.context,
        )
        if not result.ok or result.data is None:
            return ExecutionResult(error=self._why(result, f"steering with {action.backend}"))
        data = result.data
        if not data.ran or not data.structures:
            reason = data.availability.reason or "the backend produced no structures"
            return ExecutionResult(error=f"{action.backend} unavailable: {reason}")
        report = self._score_structure(
            Path(data.structures[0]),
            Path(data.confidences[0]) if data.confidences else None,
            None,
            chain_ids={c.label: c.label for c in spec.chains},
        )
        if report is None:
            return ExecutionResult(error="the steered backend produced an unscorable structure")
        return ExecutionResult(prediction_name=f"{self.target.id}__steer", report=report)

    # --------------------------------------------------------------- pipeline
    async def _submit_wait_score(
        self,
        spec: TargetSpec,
        intervention: str,
        *,
        seeds: int | None = None,
        samples: int | None = None,
        msa_sources: dict[str, dict] | None = None,
        residue_maps: dict[str, list[int]] | None = None,
        cropped_chains: dict[str, int] | None = None,
    ) -> ExecutionResult:
        payload: dict[str, Any] = {
            "target": spec.model_dump(mode="json"),
            "intervention": intervention,
            "out_dir": str(self.out_dir),
            "seeds": seeds if seeds is not None else self.seeds,
            "samples": samples if samples is not None else self.samples,
            "dry_run": False,
        }
        if self.gpu_tier:
            payload["gpu_tier"] = self.gpu_tier
        if msa_sources:
            payload["msa_sources"] = msa_sources
        if self.shared_cache_dir:
            # `run_af3_job` drops this if af3 would refuse it, which is the
            # normal state before the first search finishes.
            payload["msa_from"] = [str(self.shared_cache_dir)]

        submitted = self.tool("run_af3_job", payload, self.context)
        if not submitted.ok or submitted.data is None:
            return ExecutionResult(error=self._why(submitted, f"submitting {intervention}"))
        job = submitted.data
        self.submissions.append(job.prediction_name)

        # `run_af3_job` reports a non-zero exit as data, not as a failure: the
        # tool ran, the pipeline refused. Without this check the executor would
        # poll for hours for a job that was never queued.
        if not job.submitted:
            # Both streams: af3 puts "Cannot place these predictions" and the
            # QOS advice on stdout, and only genuine crashes on stderr. Taking
            # stderr alone reported the one case with nothing to say.
            detail = (
                " | ".join(
                    part
                    for part in (
                        (job.stderr_tail or "").strip(),
                        (job.stdout_tail or "").strip()[-600:],
                    )
                    if part
                )
                or f"af3 exited {job.exit_code}"
            )
            return ExecutionResult(
                prediction_name=job.prediction_name,
                cropped_chains=cropped_chains,
                error=f"{job.prediction_name} was not submitted: {detail}",
            )

        waited = await self._wait(job.prediction_name)
        if not waited.done:
            failure = f" ({waited.failure})" if waited.failure else ""
            return ExecutionResult(
                prediction_name=job.prediction_name,
                gpu_hours=waited.gpu_hours,
                cropped_chains=cropped_chains,
                error=f"{job.prediction_name} ended {waited.state}{failure}: {waited.detail}",
            )

        mapped = (
            {
                job.chain_ids[label]: values
                for label, values in residue_maps.items()
                if label in job.chain_ids
            }
            if residue_maps
            else None
        )
        report = self._score_prediction(job.prediction_name, job.chain_ids, mapped)
        if report is None:
            return ExecutionResult(
                prediction_name=job.prediction_name,
                gpu_hours=waited.gpu_hours,
                cropped_chains=cropped_chains,
                error=f"{job.prediction_name} finished but produced nothing scorable",
            )
        return ExecutionResult(
            prediction_name=job.prediction_name,
            report=report,
            seeds=self._seed_observations(job.prediction_name, job.chain_ids, mapped),
            cropped_chains=cropped_chains,
            gpu_hours=waited.gpu_hours,
        )

    async def _wait(self, name: str) -> WaitOutcome:
        """Poll until the prediction is terminal, sleeping between looks.

        GPU time is measured from the poll *before* the first one that saw it
        RUNNING, to the poll that saw it finish, so queue time is not billed to
        the budget. Polling only bounds the start: the job began somewhere in
        that interval, and taking the earlier end over-counts by at most one
        poll interval. That is the right direction for a cap — under-counting
        would let a run quietly outspend its budget.

        Nothing is billed for a prediction that was never observed running and
        never finished. A job we could not find did not use a GPU, and charging
        the budget for it would be inventing a cost to go with the mystery.
        """
        started_running: float | None = None
        last_seen = self.clock()
        deadline = self.clock() + self.max_wait_s
        invisible = 0

        while True:
            result = self.tool(
                "monitor_slurm_job",
                {"out_dir": str(self.out_dir), "prediction_names": [name]},
                self.context,
            )
            now = self.clock()
            # A just-submitted prediction is not instantly visible: the
            # pipeline writes `_pipeline/` and its first status file after the
            # submitting command returns, and on a shared filesystem that can
            # lag by seconds. Giving up on the first poll would turn a race
            # into a failed run, so an unseen prediction is tolerated for a
            # bounded number of polls before it counts as missing.
            if not result.ok or result.data is None or not self._seen(result.data, name):
                invisible += 1
                why = (
                    self._why(result, "polling")
                    if not result.ok
                    else f"{name} has not appeared in the results folder yet"
                )
                if invisible > self.startup_grace_polls or now >= deadline:
                    # Never observed, so nothing to bill.
                    return WaitOutcome(
                        state="UNKNOWN",
                        detail=f"{why} (after {invisible} polls)",
                        gpu_hours=0.0,
                    )
                last_seen = now
                await self.sleep(self.poll_interval_s)
                continue
            invisible = 0
            status = self._seen(result.data, name)

            if status.state == "RUNNING" and started_running is None:
                started_running = last_seen
            if status.state in TERMINAL_STATES:
                return WaitOutcome(
                    state=status.state,
                    detail=status.detail,
                    failure=status.failure.value if status.failure else None,
                    # DONE or FAILED means it reached the GPU even if no poll
                    # caught it RUNNING. A job cancelled out of the queue did
                    # not, and is not billed.
                    gpu_hours=self._billable(
                        started_running,
                        last_seen,
                        now,
                        ran=started_running is not None or status.state in RAN_STATES,
                    ),
                )

            if now >= deadline:
                return WaitOutcome(
                    state="STOPPED",
                    detail=f"still {status.state} after {self.max_wait_s / 3600:.1f} h",
                    failure="TIMEOUT",
                    # A job that sat in the queue for the whole wall clock
                    # burned no GPU; only one we saw running did.
                    gpu_hours=self._billable(
                        started_running, last_seen, now, ran=started_running is not None
                    ),
                )

            last_seen = now
            await self.sleep(self._next_poll_in(result.data))

    @staticmethod
    def _seen(monitor, name: str):
        """The status for ``name``, or ``None`` if the pipeline has not written it.

        ``monitor_slurm_job`` answers for every name it is *asked* about, so a
        name that exists nowhere on disk still comes back -- as ``UNKNOWN``
        with no status file. Treating that as a real state is what let a
        mistyped prediction poll for two hours instead of failing in two
        minutes, so it counts as not-yet-visible here.
        """
        status = next((p for p in monitor.predictions if p.name == name), None)
        if status is None:
            return None
        if status.state == "UNKNOWN" and not getattr(status, "has_metrics", False):
            return None
        return status

    @staticmethod
    def _billable(
        started_running: float | None, last_seen: float, now: float, *, ran: bool
    ) -> float:
        """GPU-hours to charge the budget for a finished wait."""
        if not ran:
            return 0.0
        began = started_running if started_running is not None else last_seen
        return max(0.0, now - began) / 3600.0

    def _next_poll_in(self, monitor) -> float:
        """How long to wait before looking again.

        The monitor says how long its own rate limiter wants; honour that
        rather than a local constant, so one place decides the cadence.
        """
        suggested = getattr(monitor, "seconds_until_next_query", None)
        return max(float(suggested or 0.0), self.poll_interval_s)

    # --------------------------------------------------------------- scoring
    def _prediction_dir(self, name: str) -> Path:
        return self.out_dir / name

    def _score_prediction(
        self, name: str, chain_ids: dict[str, str], residue_maps: dict[str, list[int]] | None
    ) -> ScoreReport | None:
        directory = self._prediction_dir(name)
        return self._score_structure(
            directory / f"{name}_model.cif",
            directory / f"{name}_confidences.json",
            directory / f"{name}_summary_confidences.json",
            chain_ids=chain_ids,
            residue_maps=residue_maps,
            models=self._seed_models(name),
        )

    def _seed_models(self, name: str) -> list[Path]:
        """One model per seed, for cross-model contact persistence.

        The best-ranked sample of each seed, the same set the consensus gate
        sees: samples within a seed share a trajectory and agreeing is not
        evidence.
        """
        models = []
        for seed, sample in self._best_sample_per_seed(name):
            stem = f"{name}_seed-{seed}_sample-{sample}"
            candidate = (
                self._prediction_dir(name) / f"seed-{seed}_sample-{sample}" / f"{stem}_model.cif"
            )
            if candidate.is_file():
                models.append(candidate)
        return models

    def _score_structure(
        self,
        structure: Path,
        confidences: Path | None,
        summary: Path | None,
        *,
        chain_ids: dict[str, str],
        residue_maps: dict[str, list[int]] | None = None,
        models: list[Path] | None = None,
    ) -> ScoreReport | None:
        if not structure.is_file():
            return None
        payload: dict[str, Any] = {"structure": str(structure), "compute_physics": True}
        if models:
            payload["models"] = [str(path) for path in models]
        if confidences and confidences.is_file():
            payload["confidences"] = str(confidences)
        if summary and summary.is_file():
            payload["summary"] = str(summary)
        if residue_maps:
            payload["residue_maps"] = residue_maps
        # A reference is an optional extra. If this run may not read it -- it
        # lives outside the sandbox, or was never fetched -- the model's own
        # scores are still worth having, and the report explains the missing
        # DockQ. Attaching it blindly cost the entire score, not just DockQ.
        reference = self.target.reference_path(self.references_dir)
        if reference and self.context.workspace.can_read(reference):
            payload["reference"] = str(reference)
            mapping = {
                chain_ids[label]: ref
                for label, ref in self.target.reference_chains.items()
                if label in chain_ids
            }
            if mapping:
                payload["chain_map"] = mapping
        scored = self.tool("score_complex_interface", payload, self.context)
        if not scored.ok or scored.data is None:
            return None
        return scored.data

    def _seed_observations(
        self, name: str, chain_ids: dict[str, str], residue_maps: dict[str, list[int]] | None
    ) -> tuple[SeedObservation, ...]:
        """One scored model per seed, for the consensus gate.

        The best-ranked sample of each seed, not every sample: the gate asks
        whether independent seeds agree, and five samples from one seed are not
        independent.
        """
        if not self.score_seeds:
            return ()
        observations = []
        for seed, sample in self._best_sample_per_seed(name):
            stem = f"{name}_seed-{seed}_sample-{sample}"
            directory = self._prediction_dir(name) / f"seed-{seed}_sample-{sample}"
            report = self._score_structure(
                directory / f"{stem}_model.cif",
                directory / f"{stem}_confidences.json",
                directory / f"{stem}_summary_confidences.json",
                chain_ids=chain_ids,
                residue_maps=residue_maps,
            )
            if report is None or not report.pairs:
                continue
            pair = report.pairs[0]
            observations.append(
                SeedObservation(
                    seed=seed,
                    ipsae=pair.ipsae,
                    ilis=pair.ilis,
                    interface_residues={k: tuple(v) for k, v in pair.interface_residues.items()},
                )
            )
        return tuple(observations)

    def _best_sample_per_seed(self, name: str) -> list[tuple[int, int]]:
        path = self._prediction_dir(name) / f"{name}_ranking_scores.csv"
        if not path.is_file():
            return []
        best: dict[int, tuple[float, int]] = {}
        try:
            with path.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    seed, sample = int(row["seed"]), int(row["sample"])
                    score = float(row["ranking_score"])
                    if seed not in best or score > best[seed][0]:
                        best[seed] = (score, sample)
        except (OSError, ValueError, KeyError):
            return []
        return [(seed, sample) for seed, (_, sample) in sorted(best.items())]

    # ----------------------------------------------------------------- detail
    @staticmethod
    def _why(result, doing: str) -> str:
        error = getattr(result, "error", None)
        if error is None:
            return f"{doing} failed for an unrecorded reason"
        return f"{doing} failed: {error.code.value}: {error.message}"


def _rank(result: ExecutionResult) -> tuple[float, float]:
    """How good a scored variant is, for picking between them.

    ipSAE2 first and iLIS to break ties: ipTM is the metric this project
    exists to stop trusting on its own, so it is not what selects a winner.
    """
    if result.report is None or not result.report.pairs:
        return (-1.0, -1.0)
    pair = result.report.pairs[0]
    return (pair.ipsae or 0.0, pair.ilis or 0.0)
